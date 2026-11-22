param(
    [Parameter(Mandatory = $true)]
    [ValidateSet('acquire','development','freeze','held','corpres-encode','corpres-fit','corpres-evaluate','figures','record')][string]$Phase,
    [string]$CodeCommit = 'HEAD'
)

$ErrorActionPreference = 'Stop'
Set-Location -LiteralPath (Resolve-Path (Join-Path $PSScriptRoot '../../..'))
$prior = 'experiments/runs/2026-11-21_h4-hubert-continuous-routes'
$source = 'local-data/h4-hubert-routes'
$cache = 'local-data/h4-mms-routes'
$run = 'experiments/runs/2026-11-22_h4-mms-continuous-routes'
$natural = 'local-data/corpres-route-transfer'
$config = 'configs/h4_mms_routes_v1.json'
$encoderRuntime = "scripts;src;$prior/reproduce;local-data/ssl-speech-jepa-runtime"
$env:PYTHONPATH = $encoderRuntime
$env:HF_HUB_OFFLINE = '1'
$env:TRANSFORMERS_OFFLINE = '1'
$env:CUBLAS_WORKSPACE_CONFIG = ':4096:8'

function Invoke-MMSStep {
    & .venv-awm/Scripts/python.exe @args
    if ($LASTEXITCODE -ne 0) { throw "MMS step failed: $args" }
}

if ($Phase -eq 'acquire') {
    $release = Get-Content -Raw $config | ConvertFrom-Json
    $folder = Split-Path -Parent $release.checkpoint
    New-Item -ItemType Directory -Path $folder -Force | Out-Null
    $base = "https://huggingface.co/$($release.repository)/resolve/$($release.revision)"
    $digests = [ordered]@{
        'config.json' = $release.release_files.'config.json'
        'preprocessor_config.json' = $release.release_files.'preprocessor_config.json'
        'pytorch_model.bin' = $release.checkpoint_sha256
    }
    foreach ($file in $digests.Keys) {
        $target = Join-Path $folder $file
        if (-not (Test-Path -LiteralPath $target -PathType Leaf)) {
            curl.exe --fail --silent --show-error --location --retry 3 --continue-at - "$base/$file" --output "$target.partial"
            if ($LASTEXITCODE -ne 0) { throw "MMS download failed for $file" }
            if ((Get-FileHash -LiteralPath "$target.partial").Hash -ne $digests[$file]) { throw "SHA256 mismatch for $file" }
            Move-Item -LiteralPath "$target.partial" -Destination $target
        }
        if ((Get-FileHash -LiteralPath $target).Hash -ne $digests[$file]) { throw "SHA256 mismatch for $file" }
    }
    exit
}

$encode = @('scripts/encode_h4_wavlm_routes.py','--config',$config,'--source',$source,
            '--source-manifest',"$prior/manifest.json",'--cache',$cache,'--run',$run)
$audit = @('scripts/analyze_h4_wavlm_routes.py','--config',$config,'--cache',$cache,'--run',$run)
if ($Phase -eq 'development') {
    Invoke-MMSStep @encode --phase development
    Invoke-MMSStep @audit --phase select
    exit
}

$layer = 'l' + (Get-Content -Raw "$run/layer_selection.json" | ConvertFrom-Json).layer
$score = @('--config',"$cache/scoring_config.json",'--cache',"$cache/$layer",'--run',"$run/$layer")
$transfer = @('scripts/train_corpres_route_transfer.py','--cache',$natural,'--run',"$run/corpres",
              '--ssl-run',$run,'--ssl-cache',$cache,'--ssl-name','mms')
switch ($Phase) {
    'freeze' {
        Invoke-MMSStep scripts/score_h4_hubert_routes.py @score --phase fit --weights "$cache/$layer/weights"
        Invoke-MMSStep scripts/freeze_contentvec_route_effects.py --cache $cache --run $run --layers $layer
        Invoke-MMSStep @audit --phase freeze
    }
    'held' {
        Invoke-MMSStep @encode --phase held
        Invoke-MMSStep scripts/score_h4_hubert_routes.py @score --phase evaluate
        Invoke-MMSStep "$prior/reproduce/verify.py" @score
        Invoke-MMSStep "$prior/reproduce/timing_matched.py" @score
        Invoke-MMSStep @audit --phase audit
        Invoke-MMSStep @encode --phase matched
    }
    'corpres-encode' {
        Invoke-MMSStep @encode --phase corpres
    }
    'corpres-fit' {
        $env:PYTHONPATH = 'scripts;src'
        Invoke-MMSStep @transfer --phase fit
    }
    'corpres-evaluate' {
        $env:PYTHONPATH = 'scripts;src'
        Invoke-MMSStep @transfer --phase evaluate
        Invoke-MMSStep scripts/report_corpres_route_transfer.py --phase summary --run "$run/corpres"
        $env:PYTHONPATH = $encoderRuntime
        Invoke-MMSStep @audit --phase transfer-intermediate
    }
    'figures' {
        $env:PYTHONPATH = 'src'
        $options = @('--native-tls','run','--quiet','--no-project','--python','3.13',
                     '--with-requirements','requirements-research.lock','python')
        $unknown = (Get-Content -Raw "$run/decision.json" | ConvertFrom-Json).effect_unidentifiable
        uv @options scripts/plot_h4_hubert_routes.py --run "$run/$layer" --unobservable @unknown --additive "$run/tables/additive.csv"
        if ($LASTEXITCODE -ne 0) { throw 'JD2 figure generation failed' }
        uv @options scripts/report_corpres_route_transfer.py --phase figures --run "$run/corpres"
        if ($LASTEXITCODE -ne 0) { throw 'CORPRES figure generation failed' }
    }
    'record' {
        $revision = git rev-parse $CodeCommit
        Invoke-MMSStep @audit --phase record --commit $revision
    }
}
