"""Append 8.13: five output heads, measured."""
from pathlib import Path

W = Path(__file__).parent
p = W.parent / "REPORT.md"
s = p.read_text()
anchor = "## 9. Failure log"
assert s.count(anchor) == 1
new = """### 8.13 Output head: four alternatives to the sigmoid, none of them better

A sigmoid cannot emit exact 0 or 1, and both are *common* targets: 86.4 % of metalness samples are
exactly 0, 41.6 % of AO samples exactly 1, 2.6 % of metalness exactly 1. Reaching them through a plain
sigmoid means pre-activations of about 17 (or underflow near -104), where the loss gradient is ~4e-8.
That is a genuinely bad parameterisation, and it is the reference model's, not something this study
chose on purpose. Four heads were tried against it, all on the recommended design and the same
recipe:

| output head | r | a | m | mean | metal MAE | metal@0 exactly 0 | metal@1 MAE | worst zero-GT false metal |
|---|---|---|---|---|---|---|---|---|
| **sigmoid (shipped)** | 0.01457 | 0.00959 | **0.01438** | **0.01284** | 0.0391 | 3.5 % | **0.2032** | **14.6 %** |
| sigmoid + 3x1 logit gain | 0.01477 | 0.01000 | 0.01957 | 0.01478 | 0.0405 | 3.7 % | 0.2552 | - |
| linear, clamp at inference only | 0.01446 | 0.00993 | 0.02028 | 0.01489 | 0.0414 | 13.6 % | 0.2217 | - |
| linear, clamped inside the loss | 0.01513 | 0.01014 | 0.01720 | 0.01415 | **0.0366** | **90.1 %** | 0.2360 | 18.4 % |
| 1.2 * sigmoid(x) - 0.1 | **0.01426** | **0.00978** | 0.02096 | 0.01500 | 0.0435 | 31.6 % | 0.2597 | 46.7 % |

What each one did, and why none is shipped:

* **Per-channel logit gain (3x1, before the sigmoid).** The optimiser used it to *soften*: learned
  gains came out at 0.19 / 0.41 / 0.85, below their 1.0 initialisation, and metalness MSE got worse.
  A gain makes saturation cheap to reach, but nothing in the objective asked for a bimodal output at
  the wrong pixels, so it loosened the output instead of tightening it.
* **Linear head.** Exact 0/1 become free and 13.6 % of zero-metalness samples do hit 0 exactly, but
  metalness MSE degrades to 0.02028. The loss penalises an unclamped overshoot that the clamped
  metric forgives, so the model hedges.
* **Linear head clamped inside the loss** (the loss then equals the metric). This is the best of the
  four on the boundary: 90.1 % of exact-zero metalness samples come out at exactly 0 and metalness
  MAE improves to 0.0366, the best metalness MAE measured in this study. It still loses on metalness
  MSE (0.01720) and its worst zero-GT texture gets worse (18.4 % of the image above 0.5).
* **1.2 * sigmoid(x) - 0.1.** Exactly 0 at x = -ln 11 and exactly 1 at x = +ln 11 - about 2.4 rather
  than 17 - with a gradient of 0.085 there instead of 4e-8. It gives the best roughness and AO
  numbers of anything measured (0.01426 / 0.00978) and the worst metalness (0.02096), plus a texture
  at 46.7 % false metal area.

**Conclusion: the output head is not what limits this model, and the plain sigmoid stays.** Every
alternative moved error *between* the two boundary populations rather than reducing it: the exact-0
metalness samples (86.4 % of pixels) and the exact-1 metalness samples (2.6 %) trade against each
other, and the metric of record is dominated by neither. The channel's squared error is concentrated
in the 11 % of interior partial-metalness samples (about 55 % of the total), which is a question
about *where*, and no output head answers it. That is the same conclusion the false-metal and label-cue
work reached from the other direction.

The one number worth keeping from this is the clamped-linear variant's metalness MAE, 0.0366 against
0.0391, together with 90.1 % exact-zero hits: if a product weights visible false metal above the MSE
average - plausible for the "wrong metalness is game over" concern - that head is a defensible
choice, at the cost of the sparse exact-1 samples and of MSE.

## 9. Failure log"""
s = s.replace(anchor, new)
p.write_text(s)
print("added 8.13,", len(s), "bytes")
