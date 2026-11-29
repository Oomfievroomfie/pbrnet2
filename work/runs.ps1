$ErrorActionPreference = "Continue"
$py = ".\.venv\Scripts\python.exe"
$log = "..\runs\$($args[0]).txt"
$tags = $args[1]
$lines = @()
foreach ($cfg in $tags.Split(";")) {
    $parts = $cfg.Trim() -split "\s+", 2
    $name = $parts[0]
    $extra = if ($parts.Length -gt 1) { $parts[1] } else { "" }
    $cmd = "$py train.py --tag $name $extra"
    $lines += "=== $cmd"
    Write-Output "=== $cmd"
    Invoke-Expression $cmd 2>&1 | ForEach-Object { $lines += $_; Write-Output $_ }
}
$lines | Set-Content $log
