param(
    [Parameter(Mandatory = $true)]
    [ValidateSet('build', 'check', 'test', 'figures')]
    [string]$Action
)

$projectRoot = Split-Path -Parent $PSScriptRoot
$previousPythonPath = $env:PYTHONPATH
Push-Location -LiteralPath $projectRoot
try {
    if (-not (Get-Command uv -ErrorAction SilentlyContinue)) {
        throw 'Install uv, or use Python 3.13 with requirements-research.lock.'
    }
    $env:PYTHONPATH = Join-Path $projectRoot 'src'
    $runOptions = @('--native-tls', 'run', '--quiet', '--no-project', '--python', '3.13', '--with-requirements', 'requirements-research.lock', 'python')
    switch ($Action) {
        'build' { & uv @runOptions scripts/build_paper.py }
        'figures' { & uv @runOptions scripts/generate_research_figures.py }
        'test' { & uv @runOptions -m unittest discover -s tests -v }
        'check' { & uv @runOptions scripts/validate_research.py }
    }
    if ($LASTEXITCODE -ne 0) { throw "Research $Action failed." }
    if ($Action -eq 'check') {
        $openSpecCommand = Get-Command openspec.cmd -ErrorAction SilentlyContinue
        if (-not $openSpecCommand) { $openSpecCommand = Get-Command openspec -ErrorAction SilentlyContinue }
        if (-not $openSpecCommand) { throw 'OpenSpec CLI 2.0.0 is required for spec validation.' }
        & $openSpecCommand.Source validate --all --strict --no-interactive
        if ($LASTEXITCODE -ne 0) { throw 'OpenSpec validation failed.' }
    }
}
finally {
    $env:PYTHONPATH = $previousPythonPath
    Pop-Location
}
