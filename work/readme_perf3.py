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

Measured on a 512x512 crop, everything per-pixel inside WebAssembly:

| rate | setup | inference | per pixel | 512x512 total |
|---|---|---|---|---|
| every pixel | 57 ms | 6.2 s | 23.6 us | 6.2 s |
| every 2nd | 32 ms | 1.55 s | 5.9 us | 1.6 s |

The trunk is 756->192->128->64->64->3, about 182 000 multiply-adds per pixel, so the matmul dominates.
Two things mattered:

* **Transposed weights plus an explicit f32x4 kernel** (`matmul_simd`): the weights are stored as
  `wt[i * houtlen + o]` so one broadcast of `x[i]` accumulates sixteen outputs (four v128 vectors).
  Benchmark on a 756x192 layer: 1.90 GMAC/s scalar, **18.58 GMAC/s vectorised**, and bit-identical
  output. Compiling the scalar dot-product form with `-msimd128` does nothing, because the compiler
  will not vectorise an accumulation across the inner loop - the vectorisation has to be written.
* This took the whole page from 108 us/px to 23.6 us/px.

For reference, PyTorch on this CPU runs the same trunk at ~4.5 us/px with a threaded SIMD BLAS, so the
page is still several times slower at full rate, but no longer by an order of magnitude.

"""
s = s[:start] + new + s[end:]
p.write_text(s, encoding="utf-8")
print("README performance updated")
