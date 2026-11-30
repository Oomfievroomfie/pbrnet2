from pathlib import Path

p = Path("web/README.md")
s = p.read_text(encoding="utf-8")
start = s.index("## Performance and streaming")
end = s.index("## Verification")
new = """## Performance and streaming

The page streams rather than blocking: `prepare()` does the per-image work, `step(n)` processes lattice
rows, and the UI drives it from a requestAnimationFrame loop with an 11 ms budget per frame, so progress
moves, the maps redraw from the partial lattice every frame, and Cancel stops at a frame boundary while
still returning what was computed. `PBR.lattice()` exposes the coarse buffer for the preview.

Measured on a 512x512 crop, all per-pixel work inside WebAssembly:

| rate | setup | inference | per pixel |
|---|---|---|---|
| every pixel | 55 ms | 28.3 s | 108 us |
| every 2nd | 31 ms | 7.0 s | 27 us |

That is matmul-bound, not descriptor-bound. The trunk is 756->192->128->64->64->3, i.e. about 182 000
multiply-adds per pixel, and it runs in scalar wasm: roughly 1.7 GMAC/s. Compiling with `-msimd128`
changes nothing, because clang will not vectorise a dot-product accumulation. The fix is a transposed
weight layout with an explicit f32x4 kernel (accumulate four outputs per broadcast of one input), which
is not written yet.

For comparison, the same model in PyTorch on this CPU reaches ~4.5 us/px for the trunk, because it uses
a threaded SIMD BLAS. So the page is roughly 20x slower than PyTorch at full rate, which the rate
control and streaming make usable but do not fix.

"""
s = s[:start] + new + s[end:]
p.write_text(s, encoding="utf-8")
print("README performance section rewritten")
