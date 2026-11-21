param([Parameter(Mandatory = $true)][ValidateSet('preflight','development','held')][string]$Phase)

$ErrorActionPreference = 'Stop'
Set-Location -LiteralPath (Resolve-Path (Join-Path $PSScriptRoot '../../..'))
$jepaPrior = 'experiments/runs/2026-11-21_h4-hubert-continuous-routes'
$jepaSource = 'local-data/h4-hubert-routes'
$jepaCache = 'local-data/h4-speech-jepa-routes'
$jepaRun = 'experiments/runs/2026-11-21_h4-speech-jepa-continuous-routes'
$jepaConfig = 'configs/h4_speech_jepa_routes_v1.json'
$jepaPython = '.venv-awm/Scripts/python.exe'
$env:PYTHONPATH = "scripts;src;$jepaPrior/reproduce;local-data/ssl-speech-jepa-runtime"
$env:HF_HUB_OFFLINE = '1'
$env:TRANSFORMERS_OFFLINE = '1'
$env:CUBLAS_WORKSPACE_CONFIG = ':4096:8'

function Invoke-JEPAStep {
    & $jepaPython @args
    if ($LASTEXITCODE -ne 0) { throw "Speech-JEPA step failed: $args" }
}

$jepaEncode = @('scripts/encode_h4_speech_jepa_routes.py', '--config', $jepaConfig, '--source', $jepaSource,
                '--source-manifest', "$jepaPrior/manifest.json", '--cache', $jepaCache, '--run', $jepaRun)
$jepaScore = @('--config', "$jepaCache/scoring_config.json", '--cache', "$jepaCache/l12", '--run', "$jepaRun/l12")

if ($Phase -eq 'preflight') {
    Invoke-JEPAStep @jepaEncode --phase preflight
}
if ($Phase -eq 'development') {
    Invoke-JEPAStep @jepaEncode --phase development
    Invoke-JEPAStep scripts/score_h4_hubert_routes.py @jepaScore --weights "$jepaCache/l12/weights" --phase fit
    Invoke-JEPAStep scripts/freeze_contentvec_route_effects.py --cache $jepaCache --run $jepaRun --layers l12
}
if ($Phase -eq 'held') {
    Invoke-JEPAStep @jepaEncode --phase test
    Invoke-JEPAStep scripts/score_h4_hubert_routes.py @jepaScore --phase evaluate
    Invoke-JEPAStep "$jepaPrior/reproduce/verify.py" @jepaScore
    Invoke-JEPAStep "$jepaPrior/reproduce/timing_matched.py" @jepaScore
    Invoke-JEPAStep "$jepaPrior/reproduce/diagnostics.py" --run "$jepaRun/l12"
    Invoke-JEPAStep @jepaEncode --phase matched
}
