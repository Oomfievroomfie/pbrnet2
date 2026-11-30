# Web frontend generator

`work/gen_web.py` reads a trained run and writes one self-contained HTML file: weights embedded,
WASM kernels embedded, no server, no dependencies. It currently generates the shippable model,
`runs/r33_stat9hint2` -> `web/pbr_infer_r33_stat9hint2.html` (1030 KB).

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
* output format: three separate maps, or a packed ORM / MRO texture
* predicted pixels: every pixel, every 2nd, every 4th (the last two blend a lattice up; measured in
  report section 8.11 as free on the metric and visibly softer at every 4th)
* WASM on/off, drag-and-drop, progress, cancel, per-run timing

What is on screen follows the output format. In `separate` mode the three channel views stay up; in
`orm` / `mro` mode they are replaced by a single view of the packed texture, drawn from the same buffer
that the download button writes, and the in-progress preview packs the lattice the same way so the
texture does not change at the last frame. Changing the format re-renders the finished result instead
of re-running the model.

## Correctness

`work/verify_web.py` generates the page, then runs the same JS in node against PyTorch on a crop of a
real texture, for both boundary modes and hints 0/0.5/1:

    python work/verify_web.py r33_stat9hint2 AA3_cauldron 96

Current result: max |diff| <= 1.4e-4, mean 4e-6, zero NaNs, all six cases.

`work/mirror.py` compares every stage (statistics, descriptor, chroma, local operator, trunk) against
the PyTorch implementation on one pixel, which is what localised the bugs during development.

`web/test_render.mjs` loads the generated page's own `render()`, `fillDownloads()` and
`drawLatticePreview()` against DOM stubs and checks which canvas each format fills and with which
channel in which slot, so the packed view is verified by the shipped code rather than by a copy of it.

`work/packed_look.py` writes the packed image the page displays, for looking at it directly.

## WASM

`web/pbr_kernels.c` is compiled by `web/build_kernels.ps1` with
`--target=wasm32 -O3 -msimd128 -funroll-loops -nostdlib`, exports every geometry kernel:

    alloc mark reset reset_all set_image build_pyramid level_w level_h ext_w ext_h ext_ptr
    set_tables set_conv row_features image_stats fetch leaky_inplace matmul_batch matmul_simd

i.e. extended image, compact pyramid, per-row features (descriptor, chroma, local operator, statistics
tail `s9`), whole-image statistics, and the SIMD matmul. Every size is an argument, so nothing is
specialised to one image. `work/test_kernels_allpx.py` + `web/test_kernels.mjs` check it against PyTorch at six
pixels (descriptor 1e-6, chroma exact, local 1e-6, logits 1e-6).

`web/wasm_gen.py` also hand-encodes a 400-byte module (no C toolchain) with the same two matmul
signatures, kept as a check on the encoding; `node web/test_wasm.mjs` verifies it against a JS
reference (3.6e-8).

## Performance and streaming

The page streams rather than blocking: `prepare()` does the per-image work, `step(n)` processes lattice
rows, and the UI drives it from a requestAnimationFrame loop with an 11 ms budget per frame, so progress
moves, the views redraw from the partial lattice every frame, and Cancel stops at a frame boundary while
still returning what was computed. `PBR.lattice()` exposes the coarse buffer for the preview.

Measured on a 512x512 crop, all per-pixel work inside WebAssembly:

| rate | setup | inference | per pixel | 512x512 total |
|---|---|---|---|---|
| every pixel | 57 ms | 6.2 s | 23.6 us | 6.2 s |
| every 2nd | 32 ms | 1.55 s | 5.9 us | 1.6 s |

The trunk is 756->192->128->64->64->3, about 182 000 multiply-adds per pixel, so the matmul dominates.
Two things mattered:

* **Transposed weights plus an explicit f32x4 kernel** (`matmul_simd`): the weights are stored as
  `wt[i * houtlen + o]` so one broadcast of `x[i]` accumulates sixteen outputs (four v128 vectors).
  Benchmark on a 756x192 layer: 1.90 GMAC/s scalar, **18.58 GMAC/s vectorised**, bit-identical output.
  Compiling the scalar dot-product form with `-msimd128` does nothing, because the compiler will not
  vectorise an accumulation across the inner loop - the vectorisation has to be written.
* This took the whole page from 108 us/px to 23.6 us/px.

For reference, PyTorch on this CPU runs the same trunk at ~4.5 us/px with a threaded SIMD BLAS, so the
page is still several times slower at full rate, but no longer by an order of magnitude.
