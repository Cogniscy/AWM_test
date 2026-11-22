param(
    [Parameter(Mandatory)]
    [ValidateSet('download', 'train', 'test', 'report', 'record')]
    [string]$Phase,
    [string]$Commit
)

$ErrorActionPreference = 'Stop'
Push-Location (Join-Path $PSScriptRoot '..\..\..')
$previousPythonPath = $env:PYTHONPATH
$previousOffline = $env:HF_HUB_OFFLINE
$previousThreads = $env:OMP_NUM_THREADS
try {
    $env:PYTHONPATH = 'src'
    $env:HF_HUB_OFFLINE = '1'
    $env:OMP_NUM_THREADS = '2'
    $python = '.venv-awm\Scripts\python.exe'
    $config = Get-Content -Raw 'configs/jd2_ssl_voicing_v1.json' | ConvertFrom-Json

    function Invoke-Experiment {
        & $python -X utf8 scripts/jd2_ssl_voicing.py --run $PSScriptRoot @args
        if ($LASTEXITCODE -ne 0) { throw "JD2 SSL experiment exited with $LASTEXITCODE" }
    }

    switch ($Phase) {
        download {
            foreach ($entry in $config.models.PSObject.Properties) {
                $model = $entry.Value
                New-Item -ItemType Directory -Force $model.directory | Out-Null
                foreach ($file in $model.files.PSObject.Properties) {
                    $path = Join-Path $model.directory $file.Name
                    if ((Test-Path -LiteralPath $path) -and ((Get-FileHash -LiteralPath $path).Hash -eq $file.Value)) {
                        continue
                    }
                    $url = "https://huggingface.co/$($model.repository)/resolve/$($model.revision)/$($file.Name)"
                    if ($model.weight_url) { $url = $model.weight_url }
                    $temporary = "$path.download"
                    curl.exe --fail --location --retry 2 --output $temporary $url
                    if (($LASTEXITCODE -ne 0) -or ((Get-FileHash -LiteralPath $temporary).Hash -ne $file.Value)) {
                        throw "Failed to download verified bytes for $path"
                    }
                    Move-Item -LiteralPath $temporary -Destination $path -Force
                }
                if ($model.weight_url) {
                    $vendor = Join-Path $model.directory 'vendor'
                    if (-not (Test-Path -LiteralPath $vendor)) {
                        git clone $model.repository $vendor
                        if ($LASTEXITCODE -ne 0) { throw 'CPC clone failed' }
                        git -C $vendor checkout --detach $model.revision
                        if ($LASTEXITCODE -ne 0) { throw 'Cannot check out CPC revision' }
                    }
                }
            }
        }
        train {
            foreach ($entry in $config.models.PSObject.Properties) {
                Invoke-Experiment --phase encode --split train --model $entry.Name
            }
            Invoke-Experiment --phase freeze
        }
        test {
            foreach ($entry in $config.models.PSObject.Properties) {
                Invoke-Experiment --phase encode --split test --model $entry.Name
            }
            Invoke-Experiment --phase evaluate
        }
        report {
            & $python -X utf8 scripts/plot_jd2_ssl_voicing.py --run $PSScriptRoot
            if ($LASTEXITCODE -ne 0) { throw 'JD2 SSL figure generation failed' }
        }
        record {
            Invoke-Experiment --phase record --commit $Commit
        }
    }
}
finally {
    $env:PYTHONPATH = $previousPythonPath
    $env:HF_HUB_OFFLINE = $previousOffline
    $env:OMP_NUM_THREADS = $previousThreads
    Pop-Location
}
