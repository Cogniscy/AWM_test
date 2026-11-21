param(
    [Parameter(Mandatory = $true)][ValidateSet('preflight','development','held','report')][string]$Phase,
    [string]$CodeCommit = 'HEAD'
)

$ErrorActionPreference = 'Stop'
Set-Location -LiteralPath (Resolve-Path (Join-Path $PSScriptRoot '../../..'))
$prior = 'experiments/runs/2026-11-21_h4-hubert-continuous-routes'
$source = 'local-data/h4-hubert-routes'
$cache = 'local-data/h4-wavjepa-routes'
$run = 'experiments/runs/2026-11-21_h4-wavjepa-continuous-routes'
$config = 'configs/h4_wavjepa_routes_v1.json'
$env:PYTHONPATH = "scripts;src;$prior/reproduce;local-data/ssl-speech-jepa-runtime;local-data/ssl-wavjepa-deps"
$env:HF_HUB_OFFLINE = '1'
$env:TRANSFORMERS_OFFLINE = '1'
$env:CUBLAS_WORKSPACE_CONFIG = ':4096:8'

function Invoke-WavJEPAStep {
    & .venv-awm/Scripts/python.exe @args
    if ($LASTEXITCODE -ne 0) { throw "WavJEPA step failed: $args" }
}

$encode = @('scripts/encode_h4_wavjepa_routes.py', '--config', $config, '--source', $source,
            '--source-manifest', "$prior/manifest.json", '--cache', $cache, '--run', $run)
$score = @('--config', "$cache/scoring_config.json", '--cache', "$cache/l12", '--run', "$run/l12")

if ($Phase -eq 'preflight') {
    Invoke-WavJEPAStep @encode --phase preflight
}
if ($Phase -eq 'development') {
    Invoke-WavJEPAStep @encode --phase development
    Invoke-WavJEPAStep scripts/score_h4_hubert_routes.py @score --weights "$cache/l12/weights" --phase fit
    Invoke-WavJEPAStep scripts/freeze_contentvec_route_effects.py --cache $cache --run $run --layers l12
}
if ($Phase -eq 'held') {
    Invoke-WavJEPAStep @encode --phase test
    Invoke-WavJEPAStep scripts/score_h4_hubert_routes.py @score --phase evaluate
    Invoke-WavJEPAStep "$prior/reproduce/verify.py" @score
    Invoke-WavJEPAStep "$prior/reproduce/timing_matched.py" @score
    Invoke-WavJEPAStep @encode --phase matched
}
if ($Phase -eq 'report') {
    $encodingPath = $env:PYTHONPATH
    try {
        $env:PYTHONPATH = 'src'
        uv --native-tls run --quiet --no-project --python 3.13 --with-requirements requirements-research.lock python scripts/plot_h4_hubert_routes.py --run "$run/l12"
        if ($LASTEXITCODE -ne 0) { throw 'WavJEPA figure generation failed' }
    }
    finally { $env:PYTHONPATH = $encodingPath }
    $revision = git rev-parse $CodeCommit
    Invoke-WavJEPAStep scripts/record_h4_speech_jepa_routes.py --config $config --cache $cache --source-run $prior --run $run --code-commit $revision
}
