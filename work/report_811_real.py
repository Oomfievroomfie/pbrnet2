"""Rewrite 8.11: one measured real optimization, one resolution trade, one memory trade."""
from pathlib import Path

W = Path(__file__).parent
p = W.parent / "REPORT.md"
s = p.read_text()
start = s.index("### 8.11 Predicting at reduced resolution")
end = s.index("## 9. Failure log")
new = """### 8.11 Inference cost: the same numbers faster, and two things that were not optimizations

Inference is the one number in this report a user would call a problem: 5.8 s per megapixel of
output. Profiling the recommended model at 1024x1024 splits it as:

| stage | 1024x1024, before |
|---|---|
| octave pyramid | 0.07 s |
| whole-image statistics | 0.19 s |
| the 672 input numbers for 1.05 M px | 3.72 s |
| trunk + local operator + gate | 4.76 s |

The input assembly was doing 223 separate `index_select` calls and then concatenating 223 tensors.
That is overhead, not arithmetic: the same numbers can be produced by three gathers per pyramid level
into one preallocated tensor, reading each level through a flat view. `sample_exact` now does that.

**It is bit-identical, and it is faster where it matters.** Verified `torch.equal` on every shape
(1024x1024, 567x688, 97x103, 33x64, 8x8, 2x3), both boundary modes, and blocks from 1 row to the
whole image; and end-to-end on three textures in both modes (`max |diff| 0.000e+00`). The holdout
metrics are unchanged to the last digit (0.01457 / 0.00959 / 0.01438). Cost, one process, idle
machine:

| | before | after |
|---|---|---|
| 1024x1024 | 7.72 s | **5.95 s** (1.30x) |
| 2048x2048 | 29.10 s | **26.88 s** (1.08x) |

The gain is larger at 1K than at 2K because the rest of the pipeline scales with pixel count while
the per-call overhead does not. Per-megapixel this is now 5.7 s, and the network (which is 70 % of the
2K total) is a dense 699->192 matmul already running at roughly 60 GFLOP/s on six threads, so there
is not much left in it without changing precision.

**Two other things were tried and are recorded as not being optimizations.**

*Predicting fewer pixels* (every 2nd or 4th, blended up) cuts the work 3.8x and 9x, and on this
metric costs nothing measurable (holdout mean 0.01271 and 0.01286 against 0.01285; the differences are
ten times below the seed spread). It is not an optimization: it is a quarter or a sixteenth of the
work producing a lower-resolution material map, and at 1:1 the every-4th map visibly smears 1-2 px
structure such as the lantern's etched hatching. It cannot be quoted as "we are faster than the
reference" either - the reference model is the model in the description, it has no variant here, and
at equal predicted-pixel count this model still costs 1.9x it.

*Storing the pyramid compactly.* Each level is `_up2` of a half-size array, so storing those arrays
and rebuilding the interpolated value at sample time is exactly equivalent - verified bit-identical
over all shapes and modes - and drops the stored levels from 573 MB to 191 MB at 2K. But it costs
**1.6x the time** (26.4 -> 43.2 s at 2K) because on-demand interpolation does four reads per level per
pixel where stored levels need one. It is in the code as `build_pyramid(..., compact=True)` and is
off by default: the right shape for it is a *banded* rebuild with a 256-row halo, which was not
built.

**Memory: still over the guidance, and this is the outstanding item.** Peak working set at 2K is
1.83 GB, of which about 0.28 GB is the interpreter before any inference happens. The stored pyramid
is 573 MB of that. `"low hundreds of MB at 2K"` is therefore still not met, and the measurement says
so plainly rather than being argued away: the remaining routes are the compact or banded pyramid
(191 MB of levels, at the time cost above) and float16 levels (287 MB, unfixed numerically).

**The contract, checked rather than argued**, for the shipped path and for the reduced-rate one:

* Output resolution is exact at odd and degenerate sizes in both modes: 567x688, 97x103, 63x65,
  33x64, 17x1, 8x8, 3x5, 2x1 and 1x1 all return the input's shape with values in [0, 1].
* One forward pass, deterministic, no positional or size-dependent weights.
* Wrapping: a roll by the whole period is exactly equivariant (max |diff| 0.000e+00). For rolls that
  are not a multiple of the coarsest octave, the every-pixel path already deviates by 0.0449 mean and
  the reduced-rate path by 0.0346, so the blending adds no equivariance error of its own.
* No seam: on four tileable sources the wrap-join seam ratio is 1.51 / 1.05 / 0.93 / 0.93 for the
  shipped path and 1.63 / 1.16 / 0.86 / 0.80 for the reduced-rate one, against 3.05 / 1.27 / 0.94 /
  2.01 for the ground truth itself.

## 9. Failure log"""

s = s[:start] + new + s[end:]
p.write_text(s)
print("rewrote 8.11,", len(s), "bytes")
