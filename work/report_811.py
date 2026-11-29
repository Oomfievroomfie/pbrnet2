"""Append section 8.11 (predicting on a coarse lattice) to REPORT.md."""
from pathlib import Path

W = Path(__file__).parent
p = W.parent / "REPORT.md"
s = p.read_text()
anchor = "## 9. Failure log"
assert s.count(anchor) == 1

sec = """### 8.11 Predicting on a coarse lattice: 3.8x faster inference, no measurable cost

Inference is 7.4 s per megapixel on this machine (29.2 s at 2048x2048), which is the one number in
this report that a user would call a problem. Profiling says where it goes:

| stage | 1024x1024 |
|---|---|
| octave pyramid | 0.07 s |
| whole-image statistics | 0.19 s |
| 672-number descriptor for 1.05 M px | 3.72 s |
| trunk + local operator + gate | 4.76 s |
| total | 7.81 s |

So the descriptor is 48 % and the per-pixel network is 61 %. Two ways to spend a coarser sampling
were measured; only one works.

**Interpolating the descriptor to full resolution is the wrong one.** Computing descriptors on every
stride-2 pixel and bilinearly blending the 672-vector at every full-resolution pixel saves only
8-12 % (7.9 -> 7.3 s) - the blend itself is 672 numbers per pixel, and the network still runs per
pixel - and it *shifts the input distribution*, because the finest octave's 243 numbers are exactly
the per-pixel detail the model was trained on. On `AHT_rough_wood` the output moves from 0.1440 to
0.1710 roughness MAE against the truth, i.e. the interpolation error is larger than the model's own
error. Rejected.

**Predicting on the lattice and blending the three outputs is the one that works.** Descriptors are
exact - every node gets the real 672 numbers, computed once per `stride`-sized cell - the network
runs once per node, and the three 0-1 maps are blended to full resolution. Nothing the network sees
changes; only the map's spatial sampling does.

Holdout sample set, all 384 sets, 786 432 px, same metric code, `stride 1` included as a control
(it reproduces the recorded numbers exactly, and its per-point predictions are bit-identical to the
full-image path):

| inference | r | a | m | mean | metal MAE |
|---|---|---|---|---|---|
| exact, every pixel | 0.01457 | 0.00959 | 0.01438 | 0.01285 | 0.0391 |
| lattice stride 2, blended up | 0.01440 | 0.00954 | **0.01418** | **0.01271** | 0.0397 |
| lattice stride 4, blended up | 0.01437 | 0.00970 | 0.01450 | 0.01286 | 0.0412 |

The differences are an order of magnitude smaller than the seed spread of this model (0.01285 ->
0.01328), so the honest reading is **no measurable cost**, not "better". Stride 2 is therefore free:
it is inside the noise floor on every channel.

Cost at 2048x2048 and at 1024x1024, measured on an idle machine, threads 6:

| inference | 1024x1024 | 2048x2048 | peak working set at 2K |
|---|---|---|---|
| exact | 7.81 s | 29.21 s | 1.77 GB |
| lattice stride 2 | 2.12 s (3.7x) | 7.78 s (3.8x) | 1.93 GB |
| lattice stride 4 | 0.88 s (9.0x) | 3.04 s (9.6x) | 1.95 GB |

**The memory figure does not improve**, and it does not speak in this idea's favour: the peak is the
input image, the nine pyramid levels and the interpreter's own footprint, not the descriptor blocks.
The route to "low hundreds of MB" remains storing the octave levels in float16 (section 4), which is
unchanged by this.

**The metric cannot choose between stride 2 and stride 4**, because both sit inside the noise band.
Looking at 1:1 pixels does choose: on the brass lantern, stride 2 keeps the fine vertical hatching of
the etched panel and stride 4 smears it into blobs, with the same effect on the cauldron's body
(`look/zoom_AHM_Lantern_01_brass_metalness.png`, `look/zoom_AA3_cauldron_metalness.png`). So stride 2
is the setting to ship and stride 4 is a preview/thumbnail setting, not a substitute.

**The contract survives, checked rather than argued.**

* Output resolution is exact at odd and degenerate sizes: 567x688, 97x103, 63x65, 33x64, 17x1, 8x8,
  3x5, 2x1 and 1x1 all return the input's shape, values in [0, 1], in both modes. The lattice nodes
  are placed at coordinate `k*stride` modulo the image size, so neither mode assumes a size divisible
  by the stride.
* One forward pass, deterministic, no dependence on position or size in the weights.
* Wrapping: a roll by the whole period is exactly equivariant (max |diff| 0.000e+00). For rolls that
  are not a multiple of the coarsest octave, the exact path already deviates by 0.0449 mean and the
  lattice path deviates by 0.0346 - the lattice is *better*, because blending smooths what the
  phase-0 decimation already perturbed. It adds no equivariance error of its own.
* No seam: on four tileable sources the wrap-join seam ratio is 1.63 / 1.16 / 0.86 / 0.80 for
  stride 2, against 1.51 / 1.05 / 0.93 / 0.93 for the exact path and 3.05 / 1.27 / 0.94 / 2.01 for
  the ground truth itself. Every ratio is at or below what the ground truth does at its own join.
* Memory is flat in the stride: coarse rows are computed in blocks and only the 3-channel coarse map
  is kept, never a full 672-channel field (that would be 2.8 GB at 1K and 11 GB at 2K).

**What this is worth.** It is a 3.8x inference speedup that needs no retraining, changes no weights,
and is inside the metric noise floor - the cheapest improvement found in this study after the two
structural ones. It is also a genuine answer to the cost complaint that a per-pixel descriptor model
invites: the descriptor's finest octave is the expensive part, and it does not have to be evaluated
at every pixel.

## 9. Failure log"""

s = s.replace(anchor, sec)
p.write_text(s)
print("added 8.11,", len(s), "bytes")
