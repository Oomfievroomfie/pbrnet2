$ErrorActionPreference = 'Stop'
$clang = 'C:\msys64\clang64\bin\clang.exe'
$args = @(
  '--target=wasm32', '-O3', '-nostdlib',
  '-Wl,--no-entry',
  '-Wl,--export=matmul',
  '-Wl,--export=matmul_batch',
  '-Wl,--export-memory',
  '-Wl,--export=__heap_base',
  '-Wl,--initial-memory=1048576',
  '-Wl,--max-memory=2147483648',
  '-Wl,--allow-undefined',
  '-o', 'matmul.wasm', 'matmul.c'
)
& $clang @args
if (Test-Path matmul.wasm) {
  Write-Output ("built: {0} bytes" -f (Get-Item matmul.wasm).Length)
} else {
  Write-Output 'build failed'
}
