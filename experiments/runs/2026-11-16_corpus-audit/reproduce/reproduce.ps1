param(
    [Parameter(Mandatory = $true)][string]$OutputDirectory,
    [string]$PartsDirectory = $env:CORPRES_PARTS_DIR
)
$ErrorActionPreference = 'Stop'
if (-not $PartsDirectory) { throw 'Set CORPRES_PARTS_DIR or pass -PartsDirectory.' }
if (Test-Path -LiteralPath $OutputDirectory) { throw 'Choose a new output directory.' }
$workDirectory = [System.IO.Path]::GetFullPath($OutputDirectory)
New-Item -ItemType Directory -Path $workDirectory | Out-Null
Get-ChildItem -LiteralPath (Join-Path $PSScriptRoot 'audit') -Filter '*.py' | ForEach-Object {
    Copy-Item -LiteralPath $_.FullName -Destination $workDirectory
}
& python (Join-Path $workDirectory 'audit_corpres.py') --parts-dir $PartsDirectory --output (Join-Path $workDirectory 'corpres_full')
if ($LASTEXITCODE -ne 0) { throw 'Archive audit failed.' }
foreach ($scriptName in @('analyze_corpres.py', 'compare_representations.py', 'supplementary_checks.py')) {
    & python (Join-Path $workDirectory $scriptName)
    if ($LASTEXITCODE -ne 0) { throw "$scriptName failed." }
}
Write-Output "Audit reproduced in $workDirectory"
