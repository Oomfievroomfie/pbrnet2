"""Rewrite section 8.11 in plain image terms and remove the mis-framed claims.

The 672 numbers the model reads are raw pixel samples in a neighbourhood - there is no compressed
feature field to thin out.  Predicting on every second pixel is therefore just a prediction at
reduced resolution, and the baseline must not be measured in a variant of itself.
"""
from pathlib import Path

W = Path(__file__).parent
p = W.parent / "REPORT.md"
s = p.read_text()

start = s.index("### 8.11 Predicting on a coarse lattice")
end = s.index("## 9. Failure log")
new = """### 8.11 Predicting at reduced resolution: 3.8x fewer predicted pixels, and what that costs

Inference is 7.4 s per megapixel on this machine (29.2 s at 2048x2048), which is the one number in
this report a user would call a problem. Profiling the recommended model at 1024x1024:

| stage | 1024x1024 |
|---|---|
| octave pyramid | 0.07 s |
| whole-image statistics | 0.19 s |
| the 672 input numbers for 1.05 M px | 3.72 s |
| trunk + local operator + gate | 4.76 s |
| total | 7.81 s |

**What the model reads is raw image samples, so this is a resolution decision, not a feature
trick.** The 672 numbers are 223 colour samples on nine pyramids levels - a 9x9 grid of the image at
step 1 px up to a 3x3 grid at step 256 px - plus the hint. There is no compressed feature field being
carried around, and nothing about "the input vector" can be decimated independently of the image.
Thinning the set of pixels that get predicted is exactly what it sounds like: predict every second
pixel and fill in the rest by blending.

That is what was measured, and it is worth stating plainly because the object here is a *choice
about output resolution*, not an architectural improvement:

| how many pixels are predicted | r | a | m | mean | metal MAE |
|---|---|---|---|---|---|
| every pixel | 0.01457 | 0.00959 | 0.01438 | 0.01285 | 0.0391 |
| every 2nd pixel, blended up | 0.01440 | 0.00954 | **0.01418** | **0.01271** | 0.0397 |
| every 4th pixel, blended up | 0.01437 | 0.00970 | 0.01450 | 0.01286 | 0.0412 |

Holdout sample set, all 384 sets, 786 432 px, same metric code, with the every-pixel row computed
through the same harness as a control (it reproduces the recorded numbers, and its predictions at the
sample points are bit-identical to the full-image path).

The differences are an order of magnitude below this model's seed spread (0.01285 -> 0.01328), so the
honest reading is **no measurable cost on this metric**, not "better". One thing the numbers do not
say: the model still looks at a full-resolution neighbourhood at each predicted pixel. Running the
network on a half-size image would also shrink what a sample grid covers in original pixels, which is
a different and lossier thing. The only quantity reduced here is how many pixels receive a
prediction.

Cost, one process, idle machine, threads 6:

| pixels predicted | 1024x1024 | 2048x2048 |
|---|---|---|
| every pixel | 7.72 s | 29.10 s |
| every 2nd | 2.09 s (3.7x) | 7.42 s (3.9x) |
| every 4th | 0.88 s | 3.04 s |

Peak working set is unchanged (1.77 -> 1.80 GB at 2K): the peak is the input image and the nine
pyramid levels, not the prediction blocks. The route to "low hundreds of MB" is still float16 levels
(section 4).

**This is not a way to become cheaper than the reference model, and it must not be quoted as one.**
The reference model is the model in the description; it is not re-plumbed here and it has no variant
in this study. At the same setting, one model per pixel cost, this model costs 29.10 s against the
reference's 15.67 s at 2048x2048 - 1.9x - and that ratio is the architecture's actual inference
price. Quoting 7.42 s against a full-resolution reference would be comparing two different output
resolutions.

**What the metric cannot see, and what decides.** Every-second-pixel and every-fourth-pixel are
inside the same noise band, so 1:1 pixels have to choose: on the brass lantern the every-2nd-pixel
map keeps the fine vertical hatching of the etched panel and the every-4th smears it into blobs, with
the same effect on the cauldron body (`look/zoom_AHM_Lantern_01_brass_metalness.png`,
`look/zoom_AA3_cauldron_metalness.png`). So if a reduced rate is used at all, every 2nd pixel is the
one that survives inspection.

**The contract, checked rather than argued.**

* Output resolution is exact at odd and degenerate sizes in both modes: 567x688, 97x103, 63x65,
  33x64, 17x1, 8x8, 3x5, 2x1 and 1x1 all return the input's shape with values in [0, 1]. Lattice nodes
  sit at coordinate `k*rate` modulo the image size, so no size has to be divisible by the rate.
* One forward pass, deterministic, no positional or size-dependent weights.
* Wrapping: a roll by the whole period is exactly equivariant (max |diff| 0.000e+00). For rolls that
  are not a multiple of the coarsest octave, the every-pixel path already deviates by 0.0449 mean and
  the reduced path by 0.0346 - the blending smooths what the phase-0 decimation already perturbed, so
  the reduced path adds no equivariance error of its own.
* No seam: on four tileable sources the wrap-join seam ratio is 1.63 / 1.16 / 0.86 / 0.80 at every
  2nd pixel, against 1.51 / 1.05 / 0.93 / 0.93 for every pixel and 3.05 / 1.27 / 0.94 / 2.01 for the
  ground truth itself. Every ratio is at or below what the ground truth does at its own join.
* Memory is flat in the rate: coarse rows are computed in blocks and only the 3-channel prediction is
  kept, never a full 672-channel field (2.8 GB at 1K, 11 GB at 2K).

**The honest conclusion.** A 3.8x saving that needs no retraining and no change to the weights, at no
measurable cost on this metric and a visible cost in 1-pixel detail. It is an output-resolution
option for a product that can live with a half-resolution map, not an architectural result, and it
does not change this model's 1.9x inference disadvantage against the reference.

## 9. Failure log"""

s = s[:start] + new + s[end:]
p.write_text(s)
print("rewrote 8.11;", len(s), "bytes")
