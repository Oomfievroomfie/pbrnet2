$ErrorActionPreference = "Continue"
$py = ".\.venv\Scripts\python.exe"
$tags = @("r7_baseline", "r7_descrnet", "r7_descrglobal", "r7_msunet", "r7_pyrconv", "r7_dilated")

Write-Output "=== final eval (sample-level subsets)"
& $py final_eval.py --tags @tags
& $py final_eval.py --tags "r7_baseline_s1" "r7_descrnet_s1"

Write-Output "=== boundary"
foreach ($t in $tags) { & $py test_boundary.py --run "../runs/$t" --out "../runs/boundary_$t.json" }

Write-Output "=== inference cost"
& $py infer_bench.py --runs @tags --size 2048

Write-Output "=== render"
& $py render.py --prefix "r7_" --outdir "../outputs_r7" --textures AA3_cauldron AHM_metal_trash_can AA_ring2 AHT_rough_wood "AZ_wood floor 1" AHT_rocky_terrain AM_BP5 Bricks049#1K Chainmail002#1K Wood060#1K

Write-Output "=== report table"
& $py report.py @tags
Write-Output "=== done"
