param(
    [Parameter(Mandatory)]
    [ValidateSet('development','train','held','figures','record')][string]$Phase,
    [ValidateSet('cpc','pantagruel','w2vbert')][string[]]$Model = @('cpc','pantagruel','w2vbert'),
    [string]$Commit
)

$ErrorActionPreference = 'Stop'
Push-Location -LiteralPath (Join-Path $PSScriptRoot '../../..')
$previousPythonPath = $env:PYTHONPATH
$previousOffline = $env:HF_HUB_OFFLINE
$previousThreads = $env:OMP_NUM_THREADS
$previousCuda = $env:CUBLAS_WORKSPACE_CONFIG
try {
    $env:PYTHONPATH = 'src;scripts;experiments/runs/2026-11-21_h4-hubert-continuous-routes/reproduce'
    $env:HF_HUB_OFFLINE = '1'
    $env:OMP_NUM_THREADS = '2'
    $env:CUBLAS_WORKSPACE_CONFIG = ':4096:8'

    function Invoke-Study {
        & .venv-awm/Scripts/python.exe -X utf8 @args
        if ($LASTEXITCODE -ne 0) { throw "H4 JD2 study failed ($LASTEXITCODE): $args" }
    }

    if ($Phase -eq 'record') {
        Invoke-Study scripts/h4_new_ssl_routes.py --phase record --commit $Commit
    }
    elseif ($Phase -eq 'figures') {
        Invoke-Study scripts/plot_h4_new_ssl_routes.py
    }
    else {
        foreach ($key in $Model) {
            if ($Phase -eq 'development') {
                Invoke-Study scripts/encode_h4_new_ssl_routes.py --model $key
                Invoke-Study scripts/h4_new_ssl_routes.py --phase screen --model $key
            }
            else {
                Invoke-Study scripts/h4_new_ssl_routes.py --phase $Phase --model $key
            }
        }
    }
}
finally {
    $env:PYTHONPATH = $previousPythonPath
    $env:HF_HUB_OFFLINE = $previousOffline
    $env:OMP_NUM_THREADS = $previousThreads
    $env:CUBLAS_WORKSPACE_CONFIG = $previousCuda
    Pop-Location
}
