from pathlib import Path

p = Path(__file__).resolve().parent.parent / "REPORT.md"
s = p.read_text()
anchor = "## 9. Failure log"
NEW = '''### 8.8 What cue the labels actually support, and three attempts to hand it to the model

Before changing the architecture again, I checked whether "bright means metal" is even true in this
dataset (`work/label_cue.py`, `work/label_texture.py`), over all 384 materials:

| cue | metal materials | non-metal materials | correlation with "has metal" |
|---|---|---|---|
| mean albedo luminance | 0.388 | 0.435 | **-0.116** |
| mean albedo saturation | 0.133 | 0.148 | -0.048 |
| pixel luma (metal vs non-metal pixels) | 0.441 | 0.424 | - |
| pixel saturation (metal vs non-metal pixels) | 0.084 | 0.150 | - |
| fine-scale texture energy (1 px high-pass) | 0.0141 | 0.0217 | **-0.204** |

So brightness carries essentially no metal information (metal materials are if anything *darker*,
and the metal/non-metal pixel luma difference is 0.017), whereas **saturation** (0.084 against 0.150)
and especially **fine-scale texture energy** separate the classes. The "bright means metal" rule the
models use is therefore spurious, not Bayes-correct, and it is worth attacking.

The albedo sheet (`look/albedo_metal_vs_not.png`) says the same thing the numbers do: the real metal
materials are smoothly shaded - steel plate, brass vessel, brass atlas - while every false positive is
fibrous or granular (fur, brick grain, snow speckle, a dented wooden shield). Metal is smooth because
it mirrors a smooth environment.

Three attempts followed, all inside the parameter and compute brackets.

| | mean MSE | metalness MSE | worst false-metal area |
|---|---|---|---|
| `descrgate_mixw` (best so far) | 0.01477 | 0.01648 | 28.6 % |
| `descrgate_mixw`, fine-patch blur augmentation off (`--blur_p 0`) | 0.01498 | 0.01800 | 21.5 % |
| `descrtex_gate_mixw`, 27 explicit per-octave MAD features | 0.0276 | 0.0933 | - |

**Removing the blur augmentation** (which Gaussian-blurs the finest 9x9 octave on half of all samples
and therefore damages exactly the discriminative cue) reduced the worst-case false-metal area from
28.6 % to 21.5 % but made the aggregate slightly worse. Not adopted, but it is evidence that the blur
augmentation is at least partly responsible.

**Explicit texture features** - 27 per-octave mean-absolute-deviation values appended to the input,
the same treatment the chroma features got - failed badly: metalness stalled at a much worse level
from the first million pixels. Two diagnoses were tested and neither fixed it: the raw features were
2.4x larger in magnitude than the descriptor (rescaled, still 0.0263) and they were being computed
after the blur augmentation, so on half the samples they encoded "was this sample blurred" rather
than "is this material micro-textured" (recomputing from the pre-blur descriptor, still 0.0276).

**Conclusion, and what it means.** The cue that separates the classes is available in the descriptor
and the model cannot exploit it: making it explicit as a linear feature is not enough, and the
per-pixel MLP's optimisation degrades rather than improves when it is given. A deviation feature is
exactly what a small convolutional operator computes natively, which is what the convolutional
candidates have and the descriptor model does not - but those collapse to a per-texture constant

(section 3). The honest state of this thread is that the false-metal failure on smooth-but-not-metal
surfaces is diagnosed and still not fixed, and that the fix is likely a local operator over the sampled
grid (a tiny learned conv on the 9x9 patch before the MLP first layer) rather than another input
feature. That is the next experiment, not one this round completed.

'''
s = s[: s.index(anchor)] + NEW + s[s.index(anchor) :]
p.write_text(s)
print("added section 8.8")
