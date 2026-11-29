$ErrorActionPreference = "Continue"
$py = ".\.venv\Scripts\python.exe"
$tags = @("r4_baseline", "r4_descrnet", "r5_msunet_sm", "r5_pyrconv_sm", "r5_dilated_sm", "r6_descrglobal")

Write-Output "=== final eval"
& $py final_eval.py --tags @tags
$extra = @("r4_baseline_s1", "r4_descrnet_s1", "r4_descrnet_s2")
Write-Output "=== seed eval"
& $py final_eval.py --tags @extra

Write-Output "=== boundary"
foreach ($t in $tags) {
    & $py test_boundary.py --run "../runs/$t" --out "../runs/boundary_$t.json"
}
Write-Output "=== qualitative"
& $py qualitative.py --tags "r4_baseline" "r4_descrnet"
Write-Output "=== inference cost"
& $py infer_bench.py --runs @tags --size 2048
Write-Output "=== report table"
& $py report.py @tags
Write-Output "=== done"
