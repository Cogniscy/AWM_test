param(
    [Parameter(Mandatory)]
    [ValidateSet('development', 'train', 'test', 'record')]
    [string]$Phase,
    [string]$Commit
)

$ErrorActionPreference = 'Stop'
Push-Location (Join-Path $PSScriptRoot '..\..\..')
$previousPythonPath = $env:PYTHONPATH
try {
    $env:PYTHONPATH = 'src'
    $python = '.venv-awm\Scripts\python.exe'
    $script = 'scripts/jd2_mfcc_voicing.py'
    New-Item -ItemType Directory -Force 'local-data/jd2-mfcc-voicing' | Out-Null

    function Run-Phase {
        & $python $script @args
        if ($LASTEXITCODE -ne 0) { throw "JD2 MFCC experiment exited with $LASTEXITCODE" }
    }

    switch ($Phase) {
        development {
            Run-Phase --phase synth --split development
            Run-Phase --phase audit --split development
        }
        train {
            Run-Phase --phase synth --split train
            Run-Phase --phase fit
        }
        test {
            $freeze = 'local-data/jd2-mfcc-voicing/frozen.json'
            $expected = (Get-FileHash (Join-Path $PSScriptRoot 'results/frozen.json')).Hash
            if ((Get-FileHash $freeze).Hash -ne $expected) {
                throw 'The local fit differs from the frozen result.'
            }
            Run-Phase --phase synth --split test
            Run-Phase --phase evaluate --run $PSScriptRoot
        }
        record {
            Run-Phase --phase record --run $PSScriptRoot --commit $Commit
        }
    }
}
finally {
    $env:PYTHONPATH = $previousPythonPath
    Pop-Location
}
