import sys
from pathlib import Path

p = Path(__file__).resolve().parent.parent / "REPORT.md"
s = p.read_text()

NEW = '''## 8. Second round: what the images said, and three alterations

The first round compared architectures. The metalness channel then became the priority (a wrong
metalness map makes a texture unusable; a mediocre roughness map does not), so the next round
started from `descrnet` and asked what the *spatial distribution* of the output was wrong about.

### The diagnosis, from looking at GT against prediction as images

Rendered with `work/look.py` into `look/`: GT and every model's metalness side by side at 512 px,
plus per-pixel `|pred - GT|` maps for `descrnet`. Five observations, none of which statistics had
surfaced:

1. `AHM_Lantern_01_brass` is a brass atlas, white nearly everywhere, with two large black
   non-metal rectangles. `descrnet`'s difference map is **bright over exactly those rectangles**: the
   entire error is one whole non-metal region called metal.
2. `AHM_horse_head` is a uniformly bright steel atlas; `baseline` returns almost the whole sheet
   black and `descrnet` returns it patchy with the wrong polarity over large areas.
3. `MetalPlates013` shows the polarity win that made `descrnet` beat `baseline`: `baseline` gives a
   dark field with bright streaks (inverted), `descrnet` gives a bright field with dark rust streaks
   that line up with the GT.
4. `AA3_cauldron`: every model is wrong over whole regions, not at boundaries - the descriptor models
   put their brightness on the specular highlights and on the wall behind, never on the brass body;
   the conv models produce the cleanest object silhouette of the six and then fill it with one level.
5. Inside metal regions the descriptor models modulate metalness with the albedo relief, while GT
   metalness is piecewise constant. That is a clean-but-slightly-wrong mask versus a speckled one -
   precisely the difference between usable and not.

So the error is **region polarity and region level**, not localisation, and the two worst cases are
warm-metal-versus-neutral-surface confusions. In raw RGB that is a quadratic decision. Three
alterations followed.

### 8.1 Explicit chroma features: `descrcolour` (171 715 params, +5.2 %)

27 extra inputs: per-octave saturation and the two colour differences r-b and g-b, taken from the
centre sample of each of the nine levels (`descriptor.colour_feats`, computed from the already
augmented descriptor, so no pool rebuild). First layer becomes 699 -> 192. Training cost unchanged
(299 s vs 296 s).

| holdout sample set | `descrnet` | `descrcolour` |
|---|---|---|
| roughness MSE | 0.01708 | **0.01662** |
| AO MSE | 0.01014 | **0.01006** |
| metalness MSE | 0.02299 | **0.02242** |
| mean MSE | 0.01674 | **0.01637** |
| mean MAE | 0.0737 | **0.0733** |

Small but uniform, on all three channels. What the images show is less uniform: the brass lantern's
two non-metal rectangles go from **bright (called metal) to black (correct)**, and the cauldron body
goes from darker than its background to brighter, i.e. the two worst region-polarity failures are
substantially fixed. Against that, the steel `AHM_horse_head` atlas gets *worse* - it goes from
patchy to mostly dark - because "desaturated means non-metal" is a shortcut the new features enable
and it is wrong for steel and aluminium. The aggregate did not catch that regression because it is
one set out of 384; the image did.

A metalness channel weight of 2 (`--w 1 1 2`, same architecture) is worse on every channel
(holdout mean MSE 0.01807) and is rejected.

### 8.2 Mix-aware set sampling: rejected

Hypothesis from observation 4/5: a within-image metalness decision only exists in the sets whose
metalness map is spatially mixed. `4p(1-p)` over a set's metalness map is near 0 for the 282
all-zero sets and near 1 for the ~40 mixed ones; weighting the sampler by `1 + 3*4p(1-p)` gives the
mixed sets 4x the exposure at no cost.

It made everything worse:

| | mean MSE | metalness MSE | roughness MSE |
|---|---|---|---|
| `descrnet` | 0.01674 | 0.02299 | 0.01708 |
| `descrnet` + mix weights | 0.01932 | 0.02765 | 0.01953 |
| `descrcolour` | 0.01637 | 0.02242 | 0.01662 |
| `descrcolour` + mix weights | 0.01822 | 0.02506 | 0.01882 |

Metalness gets worse, not better, so it is not a bias/variance trade-off: up-weighting the mixed
sets lowers the share of all-zero sets, the metal prior rises, and on a holdout that is 88.7 %
non-metal pixels the false-positive side dominates. The images agree: the lantern sheet gains
bright speckle on the brass and the steel atlas is unchanged. Rejected, and the hypothesis with it.

### 8.3 What was not tried, and why

* **More parameters or more context**: the descriptor already spans +-256 px, and the failures are
  region-level polarity, so the information is present and mis-weighted rather than missing.
* **A small-kernel cleanup pass**: observation 1 is a whole-region error, and a 3x3 or 5x5 conv
  cannot flip a region larger than its kernel.
* **A coarse-scale metalness target** (supervise metalness at 4x pooled resolution to attack the
  relief modulation of observation 5) was prepared and not run: the chroma change already improved
  roughness and metalness together, so it is the next thing to try rather than something this round
  tested.

### 8.4 Net result of the round

One candidate strictly better on the metric at identical parameter bracket and training cost
(`descrcolour`: mean MSE 0.01637 vs 0.01674, 2.2 %), plus a visible fix of the worst
region-polarity failure and one visible regression on steel that the aggregate hid. Two rejected
interventions, one of them falsifying a hypothesis I had formed from the images.

'''

s = s[: s.index("## 8. Failure log")] + NEW + s[s.index("## 8. Failure log") :]
s = s.replace("## 8. Failure log", "## 9. Failure log")
s = s.replace("## 9. Reproduction", "## 10. Reproduction")
s = s.replace(
    "`runs/boundary_r7_*.json`, `runs/inference_cost.json`, `runs/reference_points.json`,\n`runs/qual_metrics.txt`, `outputs_r7/*.png`.",
    "`runs/boundary_r7_*.json`, `runs/inference_cost.json`, `runs/reference_points.json`,\n`runs/qual_metrics.txt`, `outputs_r7/*.png`, `look/*.png` (GT-vs-prediction and per-pixel error sheets).",
)
p.write_text(s)
print("inserted section 8; renumbered later sections")
