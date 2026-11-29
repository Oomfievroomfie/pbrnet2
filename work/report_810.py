"""Append section 8.10 (the frozen statistics submodel) to REPORT.md."""
from pathlib import Path

W = Path(__file__).parent
p = W.parent / "REPORT.md"
s = p.read_text()

anchor = "## 9. Failure log"
assert s.count(anchor) == 1

sec = """### 8.10 A separately trained, frozen statistics submodel: memorised perfectly, and still hurts

The last idea was structurally different from everything above: instead of asking the converter to
infer how much metal a texture carries from its own features, train that question **offline, as its
own model**, against the true per-material output statistics, then freeze it and hand its answer to
the converter as an input.

**The submodel.** 32x32 thumbnail of the albedo in, nine numbers out: mean, standard deviation and
mean absolute deviation of each of roughness / AO / metalness. Three strided convs
(3->12->16->24, BatchNorm), 4x4 feature map, linear to 9. 9 077 parameters. Trained on the same 384
materials, no crops - one row per material, so 384 rows and 3072 input numbers.

**It memorises.** Full-set MSE **0.000021**, i.e. it reproduces every material's statistics to four
decimal places. That is the intended outcome of the instruction to make it memorise.

**It does not generalise, and this must be reported with the result.** The same architecture under
leave-materials-out cross-validation (5 folds, no material in both sides):

| | MSE |
|---|---|
| held-out materials | **0.01629** |
| predicting the training fold's mean | **0.01288** |
| ratio | **1.27** |

On a material it has never seen, the submodel is *worse than a constant*. Its perfect score above is
per-material lookup, not a learned mapping from albedo to shading statistics. Under this study's
protocol (every image is training data, the reference subsets are of samples) a per-material lookup
is legitimate - all 384 materials are seen during training and the same material's statistics are
available at test time - but the two numbers have to be quoted together, and no claim of
generalisation can be built on it.

Three placements were trained, all with the head's weights frozen (`--stat_ckpt`, gradients off,
verified zero gradient on all nine head tensors) and all on the same 25 M pixel budget:

| placement | params | holdout r | a | m | mean | metal MAE | worst zero-GT metal area |
|---|---|---|---|---|---|---|---|
| none (`descrconvgate_noblur`, 8.9) | 184 392 | 0.01457 | 0.00959 | **0.01438** | **0.01285** | 0.0391 | 14.6 % |
| nine numbers as per-pixel features | 195 197 | 0.01450 | 0.00988 | 0.01920 | 0.01453 | 0.0404 | 40.5 % |
| nine numbers into the image-level gate | 193 757 | 0.01482 | 0.01002 | 0.01748 | 0.01411 | 0.0339 | 18.4 % |
| three metalness numbers into the gate | 193 565 | 0.01420 | 0.00984 | 0.01770 | 0.01391 | 0.0348 | 30.4 % |

**What the numbers say.**

1. As per-pixel features the prior is *harmful where it matters most*: metalness holdout MSE
   **+34 %**, roughness -0.5 %, AO +3 %. The aggregate monitor value hid this completely - on the
   monitor the two runs scored 0.00963 and 0.00961 - which is the third time in this study that a
   single aggregate number concealed a large opposite-signed per-channel change; the per-channel
   numbers only appeared when the curve was read directly.
2. As a gate input the prior moves the metric the other way: metalness **MAE improves 13 %**
   (0.0391 -> 0.0339, the best metalness MAE of the whole study) while metalness MSE gets 22 % worse,
   and several zero-metal materials go to exactly 0.000 (perfect) while the worst-case false-metal
   area gets worse. Fewer ordinary mistakes, more big ones.
3. Per-material, the effects are not a coherent improvement that a threshold could keep: on
   `AA_ring2` the per-pixel-feature variant is *closer in level* to the ground truth (mean 0.196 vs
   0.213 prediction against a 0.150 truth) and *further in error* (MAE 0.186 vs 0.153). The prior
   fixed the picture's brightness and broke its placement.

**Why.** The nine numbers are effectively unique per material, so they are a material ID. With an ID
available, the trunk can memorise per-material corrections for the *training pixels* of that
material; held-out pixels of the same material are different pixels, so those corrections are
mistakes there, and the model has more capacity to make them. That also explains why the roughness
and AO channels improve while metalness degrades: roughness and AO are unimodal and mostly
per-material, so a per-material level correction is right; metalness is near-binary and spatial, so
a level correction is a floor or an offset applied to every pixel of the material, which is exactly
what must not happen. And it explains the zero-GT regressions: a material ID does not tell the model
"no metal", it tells it "this material, whose training crops looked like so".

The CV ratio and these three placements agree: a scalar summary of the answer is not a usable input,
because the model already extracts material identity from its own features, and what it lacks is
*where*, which a scalar cannot carry.

## 9. Failure log"""

s = s.replace(anchor, sec)
p.write_text(s)
print("added 8.10,", len(s), "bytes")
