param(
    [Parameter(Mandatory)]
    [ValidateSet('development','freeze','held','record')][string]$Phase,
    [string]$Commit
)

$ErrorActionPreference = 'Stop'
Push-Location -LiteralPath (Join-Path $PSScriptRoot '../../..')
$previous = @{}
try {
    $envs = @{
        PYTHONPATH = 'src;scripts;experiments/runs/2026-11-21_h4-hubert-continuous-routes/reproduce;local-data/ssl-speech-jepa-runtime'
        HF_HUB_OFFLINE = '1'
        OMP_NUM_THREADS = '2'
        CUBLAS_WORKSPACE_CONFIG = ':4096:8'
    }
    foreach ($key in $envs.Keys) {
        $previous[$key] = [Environment]::GetEnvironmentVariable($key)
        [Environment]::SetEnvironmentVariable($key, $envs[$key])
    }
    function Invoke-Study {
        & .venv-awm/Scripts/python.exe -X utf8 @args
        if ($LASTEXITCODE -ne 0) { throw "Speech-JEPA stage failed: $args" }
    }
    $protocol = 'configs/h4_speech_jepa_layers_v1.json'
    if ($Phase -eq 'development') {
        Invoke-Study scripts/encode_h4_new_ssl_routes.py --protocol $protocol --model speechjepa
        Invoke-Study scripts/h4_new_ssl_routes.py --protocol $protocol --run $PSScriptRoot --phase screen --model speechjepa
    }
    elseif ($Phase -eq 'record') {
        Invoke-Study scripts/h4_new_ssl_routes.py --protocol $protocol --run $PSScriptRoot --phase record --commit $Commit
    }
    else {
        $step = if ($Phase -eq 'freeze') { 'train' } else { 'held' }
        Invoke-Study scripts/h4_new_ssl_routes.py --protocol $protocol --run $PSScriptRoot --phase $step --model speechjepa
    }
}
finally {
    foreach ($key in $previous.Keys) {
        [Environment]::SetEnvironmentVariable($key, $previous[$key])
    }
    Pop-Location
}
