$ErrorActionPreference = 'Stop'
$clang = 'C:\msys64\clang64\bin\clang.exe'
$args = @(
  '--target=wasm32', '-O3', '-msimd128', '-funroll-loops', '-nostdlib',
  '-Wl,--no-entry',
    '-Wl,--export=alloc', '-Wl,--export=mark', '-Wl,--export=reset', '-Wl,--export=reset_all',
  '-Wl,--export=set_image', '-Wl,--export=build_pyramid',
  '-Wl,--export=level_w', '-Wl,--export=level_h',
  '-Wl,--export=ext_w', '-Wl,--export=ext_h', '-Wl,--export=ext_ptr',
  '-Wl,--export=set_tables', '-Wl,--export=set_conv',
  '-Wl,--export=row_features', '-Wl,--export=matmul_batch', '-Wl,--export=matmul_simd',
  '-Wl,--export=image_stats', '-Wl,--export=fetch', '-Wl,--export=leaky_inplace',
  '-Wl,--export-memory',
  '-Wl,--initial-memory=1048576',
  '-Wl,--max-memory=2147483648',
  '-Wl,--allow-undefined',
  '-o', 'pbr_kernels.wasm', 'pbr_kernels.c'
)
& $clang @args
if (Test-Path pbr_kernels.wasm) {
  Write-Output ("built: {0} bytes" -f (Get-Item pbr_kernels.wasm).Length)
} else {
  throw 'build failed'
}
