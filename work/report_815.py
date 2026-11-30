"""Append 8.15: a statistics prior that cannot memorise, and what it is worth."""
from pathlib import Path

W = Path(__file__).parent
p = W.parent / "REPORT.md"
s = p.read_text()
anchor = "## 9. Failure log"
assert s.count(anchor) == 1
new = """### 8.15 A statistics prior that cannot memorise, and why it is not the answer

The prior in 8.10 predicts nine per-material output statistics from a 32x32 thumbnail with a 9 077
parameter convolutional head. With 384 materials it can key on identity, and the leave-materials-out
test says exactly that: 1.27x the fold mean, i.e. worse than a constant.

**A prior that cannot do that.** Six numbers computed from the same whole-texture statistics the model
already receives - mean luma, saturation, fine-scale colour variation, coarse luma, channel spread,
chroma ratio - into a ridge regression for one target, the material's metalness prevalence. Seven
parameters against 384 materials, and a test that cannot be passed by memorising:

| evaluation | MSE | fold-mean MSE | ratio |
|---|---|---|---|
| 5-fold over materials | 0.00265 | 0.00365 | 0.726 |
| leave-one-family-out (130 families; all 35 `AA*` sets held out together) | 0.00294 | 0.00375 | **0.784** |
| squared-exponential-style tiny MLP, h=4 / h=8 | 0.00266 / 0.00271 | 0.00365 | 0.730 / 0.744 |

The MLPs do **no better than the linear fit**, which is the useful part: there is a real, weak,
essentially linear transferable signal (22 % of variance under family holdout), and no capacity effect
to confuse it with. The strongest single cue is material-level fine-scale colour variation
(corr +0.51 with metalness prevalence) - note the opposite sign to the *pixel-level* fine-texture cue
measured in 8.8 (-0.20), because a metal atlas is a busy image that is locally smooth.

**Three ways of using it, all measured.**

| use | metalness MSE | mean | verdict |
|---|---|---|---|
| nothing (scaled head, 8.14) | 0.02096 | 0.01500 | - |
| hard moment match: scale each map to the predicted prevalence, alpha 0.25 / 1.0 | 0.02693 / 0.05786 | 0.01699 / 0.02730 | much worse |
| as the gate's only input (1->1, two parameters) | 0.02685 | 0.01720 | worse than the learned gate |
| memorised nine-number head in the gate (8.14) | 0.01668 | 0.01349 | best on this data, 1.27x out of distribution |

*Moment matching fails for a quantifiable reason*: explaining 22 % of the variance leaves a residual
of 0.054 against a target spread of 0.060, so per-set rescaling multiplies the prior's noise rather
than correcting the model. A weak signal must enter as something the optimiser can weight, not as a
constraint.
*Greedy parameter reduction fails too*: replacing the 54-input learned gate with two parameters on the
prior costs metalness 0.02096 -> 0.02685. The learned gate was already extracting the transferable
part of those statistics, and it does it better than the hand-fitted function.
*And the memorised head still wins on this dataset* - which is the honest statement of the tension:
per-material identity is genuinely informative here, and nothing that refuses to learn it competes
with something that exploits it. The generalising prior is the one that would survive a new material;
the memorised one is what scores well on 384 materials that are all in the training set.

**Conclusion.** A non-memorising statistics prior is real but weak (0.784 under family holdout), its
hard use is counterproductive, and its soft use is redundant with the gate that already exists. The
value of building it was to establish that number: a deployer who cannot rely on having seen the
material should expect a metalness-prevalence prior to be about 22 % better than a constant, not the
20 % metalness improvement the memorised head appears to give.

## 9. Failure log"""
s = s.replace(anchor, new)
p.write_text(s)
print("added 8.15,", len(s), "bytes")
