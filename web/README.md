# Web frontend generator

`work/gen_web.py` reads a trained run and writes one self-contained HTML file: weights embedded,
no server, no dependencies. It currently generates the shippable model,
`runs/r33_stat9hint2` -> `web/pbr_infer_r33_stat9hint2.html` (1018 KB).

    python work/gen_web.py --run runs/r33_stat9hint2 --out web/pbr_infer_r33_stat9hint2.html

## What the page does, in order

1. **Image -> extended domain.** The image is extended by `EXT = 128` px with the chosen rule
   (wrap or replicate), matching `descriptor.extend_img`.
2. **Compact pyramid.** Eight half-size decimation arrays, built with the reference's `_down2`
   (surplus pair of samples, then 2x2 box average) and `_up2` (phase-0 interpolation, rows before
   columns). Only the half-size arrays are kept, so a 2K image needs ~1/4 the memory of nine
   full-size levels.
3. **Per-pixel descriptor.** 3 hint slots + 223 RGB samples: 9x9 at step 1, 7x7 at 2, 5x5 at 4,
   4x4 at 8 (offset -8..+16), 4x4 at 16, then 3x3 at 32/64/128/256.
4. **Chroma (27).** Per octave, `[max-min, r-b, g-b]` at that octave's centre sample.
5. **Whole-image statistics (54).** Per octave, the mean and standard deviation of each channel over
   the core region.
6. **Statistics head (9).** 54 -> 32 -> 16 -> 9 with tanh, targets in a transformed space: logit for
   the three means, log for the six std/MAD. (`data/stathead9.npz`, fitted by
   `work/fit_stathead9.py`.)
7. **Local operator (48).** 3x3 conv over the 9x9 fine grid (3->12, BN, relu), then 12->12 (BN, relu);
   the 48 features are layer-1 centre, layer-2 centre, layer-1 mean absolute deviation from centre,
   and layer-1 spatial mean.
8. **Trunk.** 756 -> 192 -> 128 -> 64 -> 64 -> 3, LeakyReLU(0.1).
9. **Head.** `1.2*sigmoid(x) - 0.1`, clamped to [0, 1]: exact 0 and 1 are reachable at
   `|logit| ~ 2.4`, where the derivative is still 0.08.
10. **Gate on metalness.** Reads the 54 statistics, the hint and the nine statistics; the manual hint
    overrides it with weight `|2*hint - 1|`, so 0.5 is exactly the learned gate and 0 or 1 is the
    operator's instruction.

## UI

* metal hint: 0.5 unknown / 0 non-metallic / 1 metallic (the override)
* boundary: wrap or clamp, matching the two inference modes
* output: three PNGs, or a packed ORM / MRO texture
* predicted pixels: every pixel, every 2nd, every 4th (the last two blend a lattice up; measured in
  report section 8.11 as free on the metric and visibly softer at every 4th)
* WASM on/off, drag-and-drop, progress, cancel, per-run timing

## WASM

`web/wasm_gen.py` hand-encodes the module bytes - no C toolchain - for two variable-size kernels,
`matmul(hin, hinlen, w, b, out, houtlen)` and `matmul_batch(hin, n, hinlen, w, b, out, houtlen)`,
with a growable exported memory. Sizes are arguments, so one 400-byte module serves every layer of any
model in this family. `node web/test_wasm.mjs` checks it against a JS reference (3.6e-8).

## Verification

`work/verify_web.py` generates the page, then runs the same JS in node against PyTorch on a crop of a
real texture, for both boundary modes and hints 0/0.5/1:

    python work/verify_web.py r33_stat9hint2 AA3_cauldron 96

Current result: max |diff| <= 1.4e-4, mean 4e-6, zero NaNs, all six cases.

`work/mirror.py` compares every stage (statistics, descriptor, chroma, local operator, trunk) against
the PyTorch implementation on one pixel, which is what localised the bugs during development.

## Performance and streaming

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

## Verification

`work/verify_web.py` generates the page, then runs the same JS in node against PyTorch on a crop of a
real texture, for both boundary modes and hints 0/0.5/1:

    python work/verify_web.py r33_stat9hint2 AA3_cauldron 96

Current result: max |diff| <= 1.4e-4, mean 4e-6, zero NaNs, all six cases.

`work/mirror.py` compares every stage (statistics, descriptor, chroma, local operator, trunk) against
the PyTorch implementation on one pixel, which is what localised the bugs during development.

## Performance and streaming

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

## Verification

`work/verify_web.py` generates the page, then runs the same JS in node against PyTorch on a crop of a
real texture, for both boundary modes and hints 0/0.5/1:

    python work/verify_web.py r33_stat9hint2 AA3_cauldron 96

Current result: max |diff| <= 1.4e-4, mean 4e-6, zero NaNs, all six cases.

`work/mirror.py` compares every stage (statistics, descriptor, chroma, local operator, trunk) against
the PyTorch implementation on one pixel, which is what localised the bugs during development.

## Performance and streaming

~150 us/px, dominated by building features in JavaScript; the hand-written WASM matmuls account for
~22 % of that.

The page streams rather than blocking: `prepare()` does the per-image work, `step(n)` processes lattice
rows, and the UI calls it from a requestAnimationFrame loop with an 11 ms budget per frame, so the
progress bar moves, the maps redraw from the partial lattice every frame, and Cancel stops at a frame
boundary while still returning what was computed. `PBR.lattice()` exposes the coarse buffer for that
preview.

`web/pbr_kernels.c` (built by `web/build_kernels.ps1`) is a C transcription of the geometry kernels -
extended image, compact pyramid, descriptor, chroma, local operator, whole-image statistics - with every
size passed as an argument. Its pyramid and statistics match PyTorch to 5e-6 in node, but the per-pixel
descriptor path is not wired into the page yet, which still uses the verified JavaScript feature
builder. Wiring it, and moving the descriptor itself into WASM, is the outstanding performance work.
