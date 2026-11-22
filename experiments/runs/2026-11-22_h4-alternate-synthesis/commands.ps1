param(
    [Parameter(Mandatory)]
    [ValidateSet('praat', 'preflight', 'jass-train', 'jass-test', 'report', 'record')]
    [string]$Phase,
    [string]$Commit
)

$ErrorActionPreference = 'Stop'
Set-Location (Join-Path $PSScriptRoot '..\..\..')
$env:PYTHONPATH = 'src'
$env:CUBLAS_WORKSPACE_CONFIG = ':4096:8'
$py = '.venv-awm\Scripts\python.exe'
$vendors = 'local-models/alternate-articulation'
$jar = "$vendors/artisynth39/artisynth_core/lib/jass.jar"
$presets = "$vendors/artisynth-tube/story_tubeshapes.txt"
$jassCache = 'local-data/h4-artisynth-panel'
$jassResult = 'local-data/h4-artisynth-run'
$jassConfig = 'configs/h4_artisynth_routes_v1.json'

function Check-Exit {
    if ($LASTEXITCODE -ne 0) { throw "Command failed with code $LASTEXITCODE" }
}

function Make-PraatSplit($Config, $Folder, $Split) {
    & $py scripts/synthesize_h4_praat_routes.py --config $Config --split $Split --output "$Folder/$Split" --workers 8
    Check-Exit
}

function Encode-Split($Config, $InputFolder) {
    & $py scripts/encode_h4_hubert_routes.py --config $Config --input $InputFolder
    Check-Exit
}

function Make-JassSplit($Split) {
    $spec = (Get-Content $jassConfig -Raw | ConvertFrom-Json).splits.$Split
    $folder = "$jassCache/$Split"
    wsl -d Ubuntu -- java -cp $jar scripts/ArtisynthRoutePilot.java $presets $folder kelly ([string]$spec.bases) ([string]$spec.seed) ($spec.noise -join ',') | Set-Content "local-data/kelly-$Split.log"
    Check-Exit
    & $py scripts/package_h4_artisynth_routes.py --config $jassConfig --input $folder
    Check-Exit
    Encode-Split $jassConfig $folder
}

switch ($Phase) {
    praat {
        $protocol = 'configs/h4_praat_routes_v1.json'
        $initial = 'local-data/h4-praat-initial.json'
        $settings = Get-Content $protocol -Raw | ConvertFrom-Json
        $settings.lung_initial = 0.15
        $settings.splits.cal.seed = 274201
        $settings.splits.cal.noise = @(274207, 274209)
        [IO.File]::WriteAllText((Join-Path (Get-Location) $initial), ($settings | ConvertTo-Json -Depth 12))
        Make-PraatSplit $initial 'local-data/h4-praat-routes' 'cal'
        foreach ($split in 'train','cal') {
            Make-PraatSplit $protocol 'local-data/h4-praat-routes-v1' $split
            Encode-Split $protocol "local-data/h4-praat-routes-v1/$split"
        }
    }
    preflight {
        foreach ($route in 'AB','BA','AH','BH','HH') {
            $code = "warning('off','all'); here=pwd; addpath(fullfile(here,'scripts')); src=fullfile(here,'local-models','alternate-articulation','tada','TADAver0.982'); tada_route_pilot(src,fullfile(here,'local-data','h4-tada-routes-v1','$route'),'$route');"
            wsl -d Ubuntu -- env QT_QPA_PLATFORM=offscreen octave --no-gui --quiet --eval $code
            Check-Exit
        }
        foreach ($solver in 'webster','kelly') {
            wsl -d Ubuntu -- java -cp $jar scripts/ArtisynthRoutePilot.java $presets "local-data/h4-artisynth-routes/$solver" $solver
            Check-Exit
        }
        foreach ($word in 'tick','kick') {
            $base = 'https://bpb-us-e2.wpmucdn.com/sites.arizona.edu/dist/f/80/files/2026/02'
            curl.exe --fail --location --silent --show-error "$base/a_$word.wav" -o "$vendors/tube-a-$word.wav"
            Check-Exit
        }
    }
    jass-train {
        Make-JassSplit 'train'
        Make-JassSplit 'cal'
        & $py scripts/score_h4_hubert_routes.py --phase fit --config $jassConfig --cache $jassCache --run $jassResult --weights "$jassCache/weights"
        Check-Exit
    }
    jass-test {
        if (-not (Test-Path "$jassResult/results/frozen.json")) { throw 'Freeze the JASS predictors before evaluating.' }
        Make-JassSplit 'test'
        & $py scripts/score_h4_hubert_routes.py --phase evaluate --config $jassConfig --cache $jassCache --run $jassResult
        Check-Exit
    }
    report {
        & $py scripts/report_h4_alternate_synthesis.py --run $PSScriptRoot
        Check-Exit
    }
    record {
        if ($Commit -notmatch '^[a-f0-9]{40}$') { throw 'Pass the full verified code commit.' }
        & $py scripts/report_h4_alternate_synthesis.py --run $PSScriptRoot --commit $Commit
        Check-Exit
    }
}
