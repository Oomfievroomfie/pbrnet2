from pathlib import Path

p = Path("web/build_kernels.ps1")
s = p.read_text(encoding="utf-8")
if "-msimd128" not in s:
    s = s.replace("'--target=wasm32', '-O3', '-nostdlib',",
                  "'--target=wasm32', '-O3', '-msimd128', '-funroll-loops', '-nostdlib',")
    p.write_text(s, encoding="utf-8")
    print("SIMD and unrolling enabled")
else:
    print("already enabled")
