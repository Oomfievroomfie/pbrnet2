# Two first-pass TEST runs of the thumbnail architecture: 33 M px each, ~2.5 min apiece on this machine.
#
# A test run is the cheapest thing that answers "does it train, does it stay stable, what do the canary maps
# look like at this point" - tens of megapixels, minutes. 240 M px and up is for testing whether a
# configuration can produce a shippable model, and is launched deliberately, one at a time, never as a first
# pass and never as a pair on spec.
$ErrorActionPreference = 'Stop'
Set-Location 'C:\Users\wareya\dev\pbrnet4'
$env:DEV = 'CL'
$env:PARALLEL = '0'
$env:XDG_CACHE_HOME = 'C:\Users\wareya\dev\pbrnet4\.tgc'
$py = 'work\.venv\Scripts\python.exe'

$budget = if ($env:THUMB_BUDGET) { $env:THUMB_BUDGET } else { '33330000' }   # 33 M px = 1017 steps

$arms = @(
    @{ tag = 't8_s0'; seed = 0 },
    @{ tag = 't8_s1'; seed = 1 }
)

foreach ($a in $arms) {
    $cli = @('work\tg_train.py', '--tag', $a.tag,
             '--model', 'descrconvgate_thumb8hint2', '--init', 'fresh',
             '--budget', $budget, '--bs_pixels', '32768', '--lr', '0.017',
             '--weighted', '--gate_lambda', '1.0', '--expo',
             '--seed', "$($a.seed)", '--n_monitors', '10')
    Write-Output "=== $($a.tag) seed=$($a.seed) budget=$budget px (test pass) ==="
    & $py @cli *>&1 | Tee-Object -FilePath "runs\$($a.tag).txt"
    if ($LASTEXITCODE -ne 0) { throw "$($a.tag) failed with exit $LASTEXITCODE" }
}
Write-Output "done"
