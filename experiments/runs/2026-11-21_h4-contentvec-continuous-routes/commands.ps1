param(
    [Parameter(Mandatory = $true)]
    [ValidateSet('export','development','held','report')]
    [string]$Phase,
    [string]$CodeCommit = 'HEAD'
)

$ErrorActionPreference = 'Stop'
Set-Location -LiteralPath (Resolve-Path (Join-Path $PSScriptRoot '../../..'))
$routeSource = 'local-data/h4-hubert-routes'
$routePrior = 'experiments/runs/2026-11-21_h4-hubert-continuous-routes'
$routeCache = 'local-data/h4-contentvec-routes-cuda'
$routeExport = 'local-data/h4-contentvec-route-export-v2'
$routeRun = 'experiments/runs/2026-11-21_h4-contentvec-continuous-routes'
$routeConfig = 'configs/h4_contentvec_routes_v1.json'
$routeGPU = '.venv-awm/Scripts/python.exe'
$routeCPU = '.venv-contentvec/Scripts/python.exe'
$env:PYTHONPATH = "scripts;src;$routePrior/reproduce"
$env:CUBLAS_WORKSPACE_CONFIG = ':4096:8'

function Invoke-RouteStep {
    $routeProgram, $routeArguments = $args
    & $routeProgram @routeArguments
    if ($LASTEXITCODE -ne 0) { throw "Failed: $routeProgram $routeArguments" }
}

if ($Phase -eq 'export') {
    Invoke-RouteStep $routeCPU scripts/export_contentvec_route_encoder.py --config $routeConfig --development "$routeSource/train" --output $routeExport
    exit
}

$routeExtract = @('scripts/encode_h4_contentvec_routes.py', '--config', $routeConfig, '--source', $routeSource,
                  '--source-manifest', "$routePrior/manifest.json", '--cache', $routeCache, '--run', $routeRun,
                  '--exported-encoder', $routeExport)
if ($Phase -eq 'development') {
    Invoke-RouteStep $routeGPU @routeExtract --phase development
    foreach ($routeLayer in @('l0','l12')) {
        Invoke-RouteStep $routeGPU scripts/score_h4_hubert_routes.py --config "$routeCache/scoring_config.json" --cache "$routeCache/$routeLayer" --run "$routeRun/$routeLayer" --weights "$routeCache/$routeLayer/weights" --phase fit
    }
    Invoke-RouteStep $routeGPU scripts/freeze_contentvec_route_effects.py --cache $routeCache --run $routeRun
}
if ($Phase -eq 'held') {
    Invoke-RouteStep $routeGPU @routeExtract --phase test
    foreach ($routeLayer in @('l0','l12')) {
        $routeArgs = @('--config', "$routeCache/scoring_config.json", '--cache', "$routeCache/$routeLayer", '--run', "$routeRun/$routeLayer")
        Invoke-RouteStep $routeGPU scripts/score_h4_hubert_routes.py @routeArgs --phase evaluate
        Invoke-RouteStep $routeGPU "$routePrior/reproduce/verify.py" @routeArgs
        Invoke-RouteStep $routeGPU "$routePrior/reproduce/timing_matched.py" @routeArgs
        Invoke-RouteStep $routeGPU "$routePrior/reproduce/diagnostics.py" --run "$routeRun/$routeLayer"
    }
    Invoke-RouteStep $routeGPU @routeExtract --phase matched
}
if ($Phase -eq 'report') {
    Invoke-RouteStep $routeGPU scripts/summarize_h4_contentvec_routes.py --run $routeRun --hubert $routePrior
    Invoke-RouteStep uv --native-tls run --quiet --no-project --python 3.13 --with-requirements requirements-research.lock python scripts/plot_h4_contentvec_routes.py --run $routeRun
    $routeHash = git rev-parse $CodeCommit
    Invoke-RouteStep $routeGPU scripts/record_h4_contentvec_routes.py --config $routeConfig --cache $routeCache --exported $routeExport --hubert $routePrior --run $routeRun --commit $routeHash
}
