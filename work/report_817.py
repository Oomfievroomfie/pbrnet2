"""Record the hint as a control channel (8.17) and update the recommendation."""
from pathlib import Path

W = Path(__file__).parent
p = W.parent / "REPORT.md"
s = p.read_text(encoding="utf-8")

anchor = "## 9. Failure log"
assert s.count(anchor) == 1
new = """### 8.17 The metallicity hint is the tool's control channel

This corrects an error made earlier in the study. The hint was described here as "an input that cannot
exist at test time" and was removed in `descrnet` on that basis. That is wrong. The tool has two usage
patterns and the hint is what distinguishes them:

* **bulk offline processing** at hint = 0.5: neutral, the pixels decide everything;
* **manual re-processing of individual problem materials** at hint = 0 or 1: a human is in the loop and
  the assertion should dominate the image, because the image is exactly what misled the tool - "this
  looks like a painting, it is a transparent subtractive overcoat on a metal underlayer", "this looks
  like fur, it is copper wire brush", "this looks like steel, it is plastic". Hint 1 does not mean
  every pixel is metal; it means "read this as a metal material", and the network still supplies the
  structure.

`DescrConvNet.forward` sets the hint slots to 0.5, so the whole convolutional branch of this study had
silently erased that control. Restoring it, in two steps:

1. **Hint reaches the trunk and the gate** (`descrconvgate_stat9hint`, 186 440 params). Training keeps
   the reference's policy - the ground-truth-derived hint with 50 % dropout to 0.5 - so the model sees
   all three regimes. This alone improved *bulk* accuracy, where the hint carries no information at
   all: metalness MAE 0.0367 -> 0.0291, metalness MSE 0.01718 -> 0.01435, mean 0.01373 -> 0.01354.
   Training with the hint asserted at 0 or 1, *and* with it neutral at 0.5, produced a better 0.5 model
   than either regime alone - the two paths reinforce each other. That is worth recording in its own
   right: the override is not a crutch that the neutral path pays for.
2. **The gate yields to the hint** (`descrconvgate_stat9hint2`, same size). The image-level gate
   multiplies the trunk's metalness by a scalar learned from image statistics, so it overrules the
   human: before this change, hint = 1 on the wooden stool moved the map from 0.005 to 0.030 only. The
   gate now mixes with weight `t = |2 * hint - 1|`:

   `gate = (1 - t) * gate_image + t * hint`

   At hint 0.5, `t = 0` and the gate is exactly the learned one, unchanged. At 0 or 1 the human's value
   takes over the image-level metallicity while the trunk keeps the structure.

Response of the predicted metalness mean to the hint, full images:

| texture | GT mean | hint 0.0 | hint 0.5 | hint 1.0 |
|---|---|---|---|---|
| `Planks024C#1K` | 0.001 | 0.000 | 0.000 | 0.021 |
| `AA3_cauldron` | 0.393 | 0.000 | 0.263 | 0.312 |
| `AHM_painted_wooden_stool` | 0.000 | 0.000 | 0.005 | **0.668** |
| `AHM_metal_trash_can` | 0.621 | 0.000 | 0.385 | 0.662 |
| `Bricks075B#1K` | 0.000 | 0.000 | 0.000 | **0.309** |
| `AA7_statue` | 0.000 | 0.000 | 0.000 | **0.223** |

The response is monotone on 40 of 40 sampled textures, hint 0 zeroes metalness on every material
including real metal (cauldron 0.263 -> 0.000), and hint 1 lifts materials the pixel model correctly
calls non-metal (stool 0.005 -> 0.668, brick 0.000 -> 0.309). Rendered: on the painted wooden stool the
hint-1 map reads as that plank made of metal, with its grain, knots and gaps still present as
structure rather than as a flat white block
(`look/hint_AHM_painted_wooden_stool_r33_stat9hint2.png`), which is what the reference model does in the
screenshots that prompted this correction.

Bulk accuracy is unharmed by the override, because at 0.5 the override weight is zero: holdout
0.01483 / 0.01020 / 0.01526, mean 0.01343, metalness MAE 0.0303 - against 0.01354 / 0.0291 for the
non-override version, i.e. within run-to-run noise of each other, with both clearly better than the
no-hint model on the priority channel.

**Consequences for the rest of the report.** `descrnet`'s hint removal is a *loss* of a required
feature, not a leak fix, and the comparison in section 8.12 attributes its gain to something that
should not have been thrown away. The reported reference numbers were evaluated at hint 0.5
(`_descriptors` builds the descriptor with 0.5), so they are bulk-mode numbers and not contaminated by
ground-truth hints.

## 9. Failure log"""
s = s.replace(anchor, new)
p.write_text(s, encoding="utf-8")
print("added 8.17;", len(s), "bytes")
