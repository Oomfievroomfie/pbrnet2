"""Append 8.16: a nine-output statistics head that cannot be a lookup."""
from pathlib import Path

W = Path(__file__).parent
p = W.parent / "REPORT.md"
s = p.read_text(encoding="utf-8")
anchor = "## 9. Failure log"
assert s.count(anchor) == 1

new = """### 8.16 A nine-output statistics head that cannot be a lookup

The head of 8.10 predicts the same nine numbers from a 32x32 thumbnail with a 9 077-parameter
convolutional stack. It stores more parameters than the table it would have to memorise (384 x 9 =
3 456 values), so per-material lookup is available to it, and the leave-materials-out test confirmed it
used one (1.27x the fold mean).

This head carries the same nine outputs - [rough, AO, metal] x [mean, std, MAD] - with an architecture
that cannot hold the table:

| | memorised head (8.10) | this head |
|---|---|---|
| input | 32x32 thumbnail, conv stack | the 54 whole-texture statistics the model already has |
| parameters | 9 077 | **2 441** (54->32->16->9) |
| values it would need to store a table | 3 456 | 3 456 to store, 2 441 available |
| targets | raw | logit for the three means, log for the six std/MAD |
| regularisation | none specified | weight decay 1e-3, cosine schedule, no dropout |
| training | all 384 materials | all 384 materials - no material split anywhere |

It fits the 384 materials it was trained on with these MAE/standard-deviation ratios, per statistic:
roughness mean 0.669, AO mean 0.386, metalness mean 0.191, roughness std 0.499, AO std 0.389, metalness
std 0.175, roughness MAD 0.484, AO MAD 0.326, metalness MAD 0.170. Those are in-sample figures - every
material is training data here by protocol - and the point of quoting them is that the fit is
imperfect, which is what a capacity-limited smooth function looks like rather than a table.

**Measured the way every candidate is measured** (sample-level `hold` split, 786 432 px, same code):

| model | r | a | m | mean | metal MAE |
|---|---|---|---|---|---|
| scaled head, no statistics (8.14) | 0.01426 | 0.00978 | 0.02096 | 0.01500 | 0.0435 |
| scaled + memorised nine numbers (8.14) | 0.01395 | 0.00984 | 0.01668 | 0.01349 | 0.0341 |
| **scaled + computed nine numbers** | 0.01416 | 0.00984 | **0.01718** | **0.01373** | **0.0367** |

It recovers most of the memorised head's benefit - metalness 0.02096 -> 0.01718 against the memorised
0.01668 - with a model that has fewer parameters than the table would need. Total model cost 186 120
parameters, inside the bracket.

**What it looks like.** On the all-black ground-truth painted stool: the prior-free scaled model paints
bright metal strokes across the plank, this model leaves it mostly dark with a few bright remnants, and
the memorised head is the darkest of the three. On the brass cauldron the computed and memorised
variants are near-indistinguishable. So the visual ordering matches the numbers rather than
contradicting them, and the residual gap to the memorised head is visible as remnants rather than as a
different kind of error.

**Honest limits.** This head is not validated against unseen materials, because that split is not
permitted here; its claim is only that it *cannot* store a per-material table, which is a statement
about capacity, not a cross-validation result. The memorised head is still better on this dataset, and
would still be the wrong thing to ship to a new material.

## 9. Failure log"""

s = s.replace(anchor, new)
p.write_text(s, encoding="utf-8")
print("added 8.16,", len(s), "bytes")
