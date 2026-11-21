param(
    [Parameter(Mandatory = $true)]
    [ValidateSet('acquire','development','freeze','held','corpres-encode','corpres','figures','record')][string]$Phase,
    [string]$CodeCommit = 'HEAD'
)

$ErrorActionPreference = 'Stop'
Set-Location -LiteralPath (Resolve-Path (Join-Path $PSScriptRoot '../../..'))
$prior = 'experiments/runs/2026-11-21_h4-hubert-continuous-routes'
$source = 'local-data/h4-hubert-routes'
$cache = 'local-data/h4-wavlm-routes'
$run = 'experiments/runs/2026-11-22_h4-wavlm-continuous-routes'
$natural = 'local-data/corpres-route-transfer'
$config = 'configs/h4_wavlm_routes_v1.json'
$env:PYTHONPATH = "scripts;src;$prior/reproduce;local-data/ssl-speech-jepa-runtime"
$env:HF_HUB_OFFLINE = '1'
$env:TRANSFORMERS_OFFLINE = '1'
$env:CUBLAS_WORKSPACE_CONFIG = ':4096:8'

function Invoke-WavLMStep {
    & .venv-awm/Scripts/python.exe @args
    if ($LASTEXITCODE -ne 0) { throw "WavLM step failed: $args" }
}

if ($Phase -eq 'acquire') {
    $release = Get-Content -Raw $config | ConvertFrom-Json
    $folder = Split-Path -Parent $release.checkpoint
    New-Item -ItemType Directory -Path $folder -Force | Out-Null
    $base = "https://huggingface.co/$($release.repository)/resolve/$($release.revision)"
    $files = @('config.json', 'preprocessor_config.json', (Split-Path -Leaf $release.checkpoint))
    $digests = @($release.release_files.'config.json', $release.release_files.'preprocessor_config.json', $release.checkpoint_sha256)
    for ($i=0; $i -lt $files.Length; $i++) {
        $file = $files[$i]
        $destination = Join-Path $folder $file
        if (-not (Test-Path -LiteralPath $destination -PathType Leaf)) {
            $partial = "$destination.partial"
            curl.exe --fail --silent --show-error --location --retry 3 --continue-at - "$base/$file" --output $partial
            if ($LASTEXITCODE -ne 0) { throw "WavLM download failed for $file" }
            if ((Get-FileHash -LiteralPath $partial -Algorithm SHA256).Hash -ne $digests[$i]) { throw "SHA256 mismatch for $file" }
            Move-Item -LiteralPath $partial -Destination $destination
        }
        if ((Get-FileHash -LiteralPath $destination -Algorithm SHA256).Hash -ne $digests[$i]) { throw "SHA256 mismatch for $file" }
    }
    exit
}

$encode = @('scripts/encode_h4_wavlm_routes.py', '--config', $config, '--source', $source,
            '--source-manifest', "$prior/manifest.json", '--cache', $cache, '--run', $run)
$analysis = @('scripts/analyze_h4_wavlm_routes.py', '--config', $config, '--cache', $cache, '--run', $run)
if ($Phase -eq 'development') {
    Invoke-WavLMStep @encode --phase development
    Invoke-WavLMStep @analysis --phase select
    exit
}

$layer = 'l' + (Get-Content -Raw "$run/layer_selection.json" | ConvertFrom-Json).layer
$layerRun = "$run/$layer"
$layers = @(@($layer,'l24') | Select-Object -Unique)
if ($Phase -eq 'freeze') {
    foreach ($candidate in $layers) {
        $candidateRun = "$run/$candidate"
        if (Test-Path -LiteralPath "$candidateRun/results/additive.json") { continue }
        $score = @('--config', "$cache/scoring_config.json", '--cache', "$cache/$candidate", '--run', $candidateRun)
        Invoke-WavLMStep scripts/score_h4_hubert_routes.py @score --weights "$cache/$candidate/weights" --phase fit
        Invoke-WavLMStep scripts/freeze_contentvec_route_effects.py --cache $cache --run $run --layers $candidate
        Invoke-WavLMStep @analysis --phase freeze --layer ($candidate.Substring(1))
    }
}
if ($Phase -eq 'held') {
    Invoke-WavLMStep @encode --phase held --literature-layer 24
    foreach ($candidate in $layers) {
        $score = @('--config', "$cache/scoring_config.json", '--cache', "$cache/$candidate", '--run', "$run/$candidate")
        Invoke-WavLMStep scripts/score_h4_hubert_routes.py @score --phase evaluate --layer-comparisons $layers.Length
        Invoke-WavLMStep "$prior/reproduce/verify.py" @score
        Invoke-WavLMStep "$prior/reproduce/timing_matched.py" @score
        Invoke-WavLMStep @analysis --phase audit --layer ($candidate.Substring(1))
    }
    Invoke-WavLMStep @encode --phase matched --literature-layer 24
}
if ($Phase -in ('corpres-encode','corpres')) {
    Invoke-WavLMStep @encode --phase corpres
}
if ($Phase -eq 'corpres') {
    $modelRuntime = $env:PYTHONPATH
    $env:PYTHONPATH = 'scripts;src'
    $transfer = @('scripts/train_corpres_route_transfer.py','--cache',$natural,'--run',"$run/corpres",
                  '--wavlm-run',$run,'--wavlm-cache',$cache)
    if (-not (Test-Path -LiteralPath "$run/corpres/fit.json")) {
        Invoke-WavLMStep @transfer --phase fit
    }
    Invoke-WavLMStep @transfer --phase evaluate
    Invoke-WavLMStep scripts/report_corpres_route_transfer.py --phase summary --run "$run/corpres"
    $env:PYTHONPATH = $modelRuntime
    Invoke-WavLMStep @analysis --phase transfer-intermediate
}
if ($Phase -eq 'figures') {
    $env:PYTHONPATH = 'src'
    $options = @('--native-tls','run','--quiet','--no-project','--python','3.13',
                 '--with-requirements','requirements-research.lock','python')
    $unknown = (Get-Content -Raw "$run/decision.json" | ConvertFrom-Json).effect_unidentifiable
    uv @options scripts/plot_h4_hubert_routes.py --run $layerRun --unobservable @unknown --additive "$run/tables/additive.csv"
    if ($LASTEXITCODE -ne 0) { throw 'JD2 figure generation failed' }
    if ($layers.Length -gt 1) {
        $unknown = (Get-Content -Raw "$run/literature/decision.json" | ConvertFrom-Json).effect_unidentifiable
        uv @options scripts/plot_h4_hubert_routes.py --run "$run/l24" --unobservable @unknown --additive "$run/literature/tables/additive.csv"
        if ($LASTEXITCODE -ne 0) { throw 'Literature comparison figure generation failed' }
    }
    uv @options scripts/report_corpres_route_transfer.py --phase figures --run "$run/corpres"
    if ($LASTEXITCODE -ne 0) { throw 'CORPRES figure generation failed' }
}
if ($Phase -eq 'record') {
    $revision = git rev-parse $CodeCommit
    Invoke-WavLMStep @analysis --phase record --commit $revision
}
