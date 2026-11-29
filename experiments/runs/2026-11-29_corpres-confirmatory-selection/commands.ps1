param(
    [Parameter(Mandatory)]
    [ValidateSet('audit','revision','figures','record')][string]$Phase,
    [string]$Commit
)

$ErrorActionPreference = 'Stop'
Push-Location -LiteralPath (Join-Path $PSScriptRoot '../../..')
$previousPythonPath = $env:PYTHONPATH
$previousThreads = $env:OMP_NUM_THREADS
$previousCuda = $env:CUBLAS_WORKSPACE_CONFIG
try {
    $env:PYTHONPATH = 'src;scripts'
    $env:OMP_NUM_THREADS = '2'
    $env:CUBLAS_WORKSPACE_CONFIG = ':4096:8'

    function Invoke-Study {
        & .venv-awm/Scripts/python.exe -X utf8 @args
        if ($LASTEXITCODE -ne 0) { throw "CORPRES follow-up failed ($LASTEXITCODE): $args" }
    }

    switch ($Phase) {
        audit {
            Invoke-Study scripts/corpres_b1_followup.py --phase audit
            Invoke-Study scripts/plot_corpres_b1_followup.py --phase audit
        }
        revision { Invoke-Study scripts/corpres_b1_followup.py --phase revision }
        figures { Invoke-Study scripts/plot_corpres_b1_followup.py --phase revision }
        record { Invoke-Study scripts/corpres_b1_followup.py --phase record --commit $Commit }
    }
}
finally {
    $env:PYTHONPATH = $previousPythonPath
    $env:OMP_NUM_THREADS = $previousThreads
    $env:CUBLAS_WORKSPACE_CONFIG = $previousCuda
    Pop-Location
}
