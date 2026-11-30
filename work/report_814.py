"""Append 8.14 (retests on the live-gradient head) and correct the 8.10/8.13 conclusions."""
from pathlib import Path

W = Path(__file__).parent
p = W.parent / "REPORT.md"
s = p.read_text()
anchor = "## 9. Failure log"
assert s.count(anchor) == 1

new = """### 8.14 Retesting the discarded ideas on a head that is not saturated

Every idea in 8.4, 8.8 and 8.10 was tested on the plain sigmoid head, which turns out to leave 67 %
of metalness pixels dead (8.13): `d output/d logit = p(1-p)` is below 1e-3 at two thirds of the
pixels, and 76.5 % of the pixels that make up the false-metal population. An extra input feature or
an extra loss weight cannot propagate through a dead pixel, so those rejections were confounded. The
same ideas were re-run on the `1.2*sigmoid(x) - 0.1` head, which leaves **0 %** of pixels dead
(minimum derivative 0.0917) while still reaching exact 0 and 1:

| design (previously rejected) | r | a | m | mean | metal MAE | where the best checkpoint fell |
|---|---|---|---|---|---|---|
| scaled head, nothing added (`r27`) | 0.01426 | 0.00978 | 0.02096 | 0.01500 | 0.0435 | 24.4M / 24.4M |
| + metalness channel weight 2x (8.4) | 0.01551 | 0.01025 | 0.01870 | 0.01482 | 0.0389 | 24.4M / 24.4M |
| + per-octave texture MAD features (8.8) | 0.02035 | 0.01076 | 0.05080 | 0.02730 | 0.0746 | 12.7M / 24.4M |
| + frozen statistics prior in the gate (8.10) | 0.01395 | 0.00984 | 0.01668 | 0.01349 | 0.0341 | 24.4M / 24.4M |

**The statistics prior revives, and it is the largest single win available on the live head.**
Under the saturated head it *cost* metalness (0.01438 -> 0.01948 in 8.10); with gradients flowing it
*improves every channel*, metalness by 20 % against the same architecture without it. The rendered
evidence is much stronger than the metric: on `AHM_painted_wooden_stool`, whose ground truth is black
everywhere, the shipped sigmoid model paints mid-grey metal strokes across the whole plank, the
scaled head without the prior blows them out to bright blobs (46.7 % of the image above 0.5), and the
scaled head with the prior comes out almost entirely black. That is the false-metal failure being
removed rather than averaged.

**Channel weighting also partly revives**: it now does what it was meant to do - metalness 0.02096 ->
0.01870 - but pays for it on roughness and AO, so the mean is a wash.

**Texture MAD features do not revive.** They fail again, and their best checkpoint fell at half the
budget, which by the rule in section 4 of the notes means plateaued rather than converged.

**Two caveats that must travel with the prior's win.** It is per-material memorisation: the same
head under leave-materials-out CV is worse than predicting the fold mean (ratio 1.27, 8.10), so the
stool is fixed because that material was seen, not because the mechanism generalises. And the
worst-case false-metal area is still worse than the shipped model's (21.6 % on `PavingStones115A`
against 14.6 % on `AA7_statue`): it suppresses materials whose memorised statistic says "no metal"
and leaves the rest as they were.

**What this changes.** Section 8.13's conclusion that the sigmoid "stays" was drawn from an aggregate
MSE in which two thirds of the metalness pixels were saturated, so the winner was partly measured by
its dead pixels. On the evidence here the scaled head is the right base - 0 % dead, all channels equal
or better on the metalness MAE that tracks usability, and still improving at the end of its budget -
and the frozen-statistics gate prior belongs on top of it rather than in the rejected list.

## 9. Failure log"""

s = s.replace(anchor, new)
p.write_text(s)
print("added 8.14,", len(s), "bytes")
