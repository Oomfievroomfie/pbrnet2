# Short A/B on the photometric-consistency fix: does restricting the jitter to ops the fingerprint can
# follow exactly (tint <= 1, gain <= 1, no gamma) cost anything at 20 M px?
#
# Both arms: fresh init, the r52 recipe's launch lr, 32768 px/step, 20 M px, two seeds.
#   e0_*  shipped jitter: tint 0.8-1.2, gain 0.55-1.5, gamma 0.7-1.45  (fingerprint cannot follow)
#   e1_*  --exact_photo:  tint 0.8-1.0, gain 0.55-1.0, no gamma        (fingerprint follows exactly)
$ErrorActionPreference = 'Stop'
Set-Location 'C:\Users\wareya\dev\pbrnet4'
$env:DEV = 'CL'
$env:PARALLEL = '0'
$env:XDG_CACHE_HOME = 'C:\Users\wareya\dev\pbrnet4\.tgc'
$py = 'work\.venv\Scripts\python.exe'

$arms = @(
    @{ tag = 'e0_s0'; seed = 0; exact = $false },
    @{ tag = 'e0_s1'; seed = 1; exact = $false },
    @{ tag = 'e1_s0'; seed = 0; exact = $true },
    @{ tag = 'e1_s1'; seed = 1; exact = $true }
)

foreach ($a in $arms) {
    $cli = @('work\tg_train.py', '--tag', $a.tag,
             '--model', 'descrconvgate_stat9hint2st2', '--init', 'fresh',
             '--budget', '20000000', '--bs_pixels', '32768', '--lr', '0.017',
             '--weighted', '--gate_lambda', '1.0', '--expo',
             '--stats_scale', '--stats_aug', '--seed', "$($a.seed)", '--n_monitors', '20')
    if ($a.exact) { $cli += '--exact_photo' }
    Write-Output "=== $($a.tag) exact=$($a.exact) seed=$($a.seed) ==="
    & $py @cli *>&1 | Tee-Object -FilePath "runs\$($a.tag).txt"
    if ($LASTEXITCODE -ne 0) { throw "$($a.tag) failed with exit $LASTEXITCODE" }
}
Write-Output "all arms done"
