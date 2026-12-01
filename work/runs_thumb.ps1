# Two seeds of the thumbnail-summary model, 240 M px each, sequentially, one job at a time.
$ErrorActionPreference = 'Stop'
Set-Location 'C:\Users\wareya\dev\pbrnet4'
$env:DEV = 'CL'
$env:PARALLEL = '0'
$env:XDG_CACHE_HOME = 'C:\Users\wareya\dev\pbrnet4\.tgc'
$py = 'work\.venv\Scripts\python.exe'

$arms = @(
    @{ tag = 'th8_s0'; seed = 0 },
    @{ tag = 'th8_s1'; seed = 1 }
)

foreach ($a in $arms) {
    $cli = @('work\tg_train.py', '--tag', $a.tag,
             '--model', 'descrconvgate_thumb8hint2', '--init', 'fresh',
             '--budget', '240000000', '--bs_pixels', '32768', '--lr', '0.017',
             '--weighted', '--gate_lambda', '1.0', '--expo',
             '--seed', "$($a.seed)", '--n_monitors', '20')
    Write-Output "=== $($a.tag) seed=$($a.seed) 240 M px ==="
    & $py @cli *>&1 | Tee-Object -FilePath "runs\$($a.tag).txt"
    if ($LASTEXITCODE -ne 0) { throw "$($a.tag) failed with exit $LASTEXITCODE" }
}
Write-Output "done"
