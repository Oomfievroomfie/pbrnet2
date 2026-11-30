"""Correct 8.15 with the real out_stats layout and per-statistic CV; annotate 8.10; add the log row."""
from pathlib import Path

W = Path(__file__).parent
p = W.parent / "REPORT.md"
s = p.read_text()

start = s.index("### 8.15 A statistics prior that cannot memorise")
end = s.index("## 9. Failure log")
new = """### 8.15 A statistics prior that cannot memorise: which statistics are even predictable?

The prior in 8.10 predicts nine per-material output statistics from a 32x32 thumbnail with a 9 077
parameter convolutional head. With 384 materials it can key on identity, and the leave-materials-out
test says so: 1.27x the fold mean, i.e. worse than a constant.

**First, the layout of the nine statistics, because assuming it wrong cost a round of this work.**
`data/out_stats.npy` is three groups of three channels, not (mean, std, MAD) per channel:

| columns | contents |
|---|---|
| 0..2 | roughness, AO, metalness **means** |
| 3..5 | their **standard deviations** |
| 6..8 | their **mean absolute deviations** |

Verified by recomputing from the maps: `AA2_dagger` has roughness mean 0.5710 / std 0.1332 / MAD
0.1163 against columns 0.5712 / 0.1332 / 0.1162.

**A prior that cannot memorise.** Six numbers computed from the whole-texture statistics the model
already receives - mean luma, saturation, fine-scale colour variation, coarse luma, channel spread,
chroma ratio - into a ridge regression, seven parameters against 384 materials, judged by
leave-materials-out. Fitted separately to each of the nine statistics:

| statistic | prior MSE | fold-mean MSE | ratio |
|---|---|---|---|
| roughness mean | 0.03001 | 0.02967 | 1.011 |
| AO mean | 0.00676 | 0.00693 | 0.975 |
| metalness mean | 0.04820 | 0.05210 | **0.925** |
| roughness std | 0.00360 | 0.00466 | **0.772** |
| AO std | 0.00486 | 0.00504 | 0.964 |
| metalness std | 0.02265 | 0.02601 | 0.871 |
| roughness MAD | 0.00294 | 0.00375 | 0.784 |
| AO MAD | 0.00352 | 0.00364 | 0.968 |
| metalness MAD | 0.01811 | 0.02061 | 0.879 |

Leave-one-family-out (130 families, all 35 `AA*` sets held out together) gives the same picture, and
a tiny MLP (h = 4, h = 8) does no better than the linear fit on the target measured (0.730 / 0.744
against 0.726 row-wise, 0.784 family-wise for roughness MAD) - so there is a real, weak, essentially
linear transferable signal with no capacity effect to confuse it.

**What that says.** Metalness prevalence - the number the gate wants - is predictable at **0.925**,
i.e. 7.5 % better than a constant, not the 22 % a first pass suggested: that first pass had been
fitted to column 6, which is roughness MAD, and the near-unity correlation that gave it away
(corr(col 6, col 3) = 0.992) is simply roughness MAD against roughness std, two statistics of the
same channel. The most predictable quantities in the whole table are roughness std and MAD (0.77-0.78);
the least predictable are the roughness mean and the AO statistics, which are close to constants
already.

**Three ways of using the prior, all worse than what exists.**

| use | metalness MSE | mean | verdict |
|---|---|---|---|
| nothing (scaled head, 8.14) | 0.02096 | 0.01500 | - |
| hard moment match to the predicted value, alpha 0.25 / 1.0 | 0.02693 / 0.05786 | 0.01699 / 0.02730 | much worse |
| as the gate's only input (1->1, two parameters) | 0.02685 | 0.01720 | worse than the learned gate |
| memorised nine-number head in the gate (8.14) | 0.01668 | 0.01349 | best on this data, 1.27x out of sample |

The moment-matching row is doubly invalid: it used the column-6 target, so it rescaled the metalness
map by a predicted *roughness MAD* divided by the map's mean. Its failure is therefore not evidence
against moment matching in principle, only against that implementation.

**Conclusion.** A non-memorising statistics prior is real but weak, and its soft use is largely
redundant with a gate that already reads the same whole-texture statistics through 1 793 parameters.
The number worth keeping is the calibrated expectation: **a deployer without the training materials
should expect a metalness-prevalence prior to be about 7.5 % better than a constant**, and that
per-material identity (which the memorised head exploits for a 20 % metalness improvement on these
384 materials) is not available to them.

## 9. Failure log"""
s = s[:start] + new + s[end:]

old = """**Nine numbers per material as a prior.**"""
if old in s:
    s = s.replace(old, old)

# annotate the misnamed variant in 8.10
old = "three metalness numbers into the gate | 193 565 |"
if old in s:
    s = s.replace(old, "the last three columns of out_stats into the gate (these are the three MADs, not "
                       "the metalness triplet - see 8.15 for the layout) | 193 565 |")

# failure log row
anchor = "| the description's memory figure treated as a requirement |"
assert s.count(anchor) == 1
row = ("| assuming the layout of `data/out_stats.npy` | a prior was fitted to column 6 believing it was "
       "metalness prevalence; column 6 is roughness MAD, so the statistic that was cross-validated, "
       "moment-matched and fed to a gate was the wrong one, and a \"metalness prevalence is predictable "
       "at 0.784\" claim had to be retracted to 0.925 | nothing checked the layout against the maps. The "
       "tell was corr(column 6, column 3) = 0.992 - two statistics of the same channel. Recompute two or "
       "three rows from the source arrays and compare before using any cached statistics table |\n"
       + anchor)
s = s.replace(anchor, row)
p.write_text(s)
print("8.15 corrected,", len(s), "bytes")
