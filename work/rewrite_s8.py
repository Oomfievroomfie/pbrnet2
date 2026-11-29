import re
from pathlib import Path

p = Path(__file__).resolve().parent.parent / "REPORT.md"
s = p.read_text()
start = s.index("## 8. Second round")
end = s.index("## 9. Failure log")

NEW = '''## 8. Second round: what the images said, and four alterations

The first round compared architectures. Metalness then became the priority (a wrong metalness map
makes a texture unusable; a mediocre roughness map does not), so this round started from `descrnet`
and asked what the *spatial distribution* of the output was wrong about.

Method: render GT and prediction side by side as images (`work/look.py`, `work/cmp.py` -> `look/`),
and score each rendered pane against the rendered GT pane per pixel (`work/pane_error.py`), reusing
the sheets rather than re-running models. Per-pixel difference between the two images, per texture.

### The diagnosis, from looking

1. `AHM_Lantern_01_brass` is a brass atlas, white nearly everywhere, with two large black non-metal
   rectangles. `descrnet`'s difference map is bright over exactly those rectangles: the error is one
   whole non-metal region called metal, not boundary noise.
2. `AHM_horse_head` is a uniformly bright steel atlas; `baseline` returns almost all of it black and
   `descrnet` returns it patchy with the wrong polarity over large areas.
3. `MetalPlates013` is the polarity win that made `descrnet` beat `baseline`: dark field with bright
   streaks (inverted) becomes a bright field with dark rust streaks that line up with the GT.
4. `AA3_cauldron`: every model is wrong over whole regions - the descriptor models put their
   brightness on the specular highlights and on the wall behind, never on the brass body; the conv
   models produce the cleanest silhouette of the six and then fill it with one level.
5. Inside metal regions the descriptor models modulate metalness with the albedo relief, while GT
   metalness is piecewise constant: a clean-but-slightly-wrong mask versus a speckled one, which is
   exactly the difference between usable and not.

So the error is **region polarity and region level**, and the worst cases are warm-metal versus
neutral-surface confusions - a quadratic decision in raw RGB.

### 8.1 Explicit chroma features: `descrcolour` (171 715 params, +5.2 %) - kept

27 extra inputs: per-octave saturation and r-b, g-b from the centre sample of each of the nine
levels (`descriptor.colour_feats`, computed from the already augmented descriptor, so no pool
rebuild). First layer 699 -> 192. Training cost unchanged (299 s vs 296 s).

| holdout mean MSE | seed 0 | seed 1 |
|---|---|---|
| `descrnet` | 0.01674 | 0.01659 |
| `descrcolour` | **0.01637** | **0.01630** |

Consistently ~2 % better on both seeds, and per-pixel better on all three channels. Per texture it
is not uniform: the lantern's non-metal rectangles go from bright (called metal) to black (correct)
and its MAE drops 0.459 -> 0.425; bricks 0.140 -> 0.132; wood 0.069 -> 0.058; but the cauldron gets
slightly worse (0.341 -> 0.359) and the steel horse-head atlas visibly darkens, because "desaturated
means non-metal" is a shortcut the new features enable and it is wrong for steel.

### 8.2 Mix-aware set sampling + chroma: `descrcolour_mixw` - better on the hard cases, worse overall

Weights of `1 + 3*4p(1-p)` per set (p = mean metalness) put up to 4x exposure on the ~77 sets whose
metalness map is spatially mixed, at no cost.

| metalness MAE / MSE, per pixel | `descrnet` | `descrcolour` | `+mixw` |
|---|---|---|---|
| AA3_cauldron | 0.341 / 0.163 | 0.359 / 0.175 | **0.235 / 0.097** |
| AHM_Lantern_01_brass | 0.459 / 0.303 | 0.425 / 0.272 | **0.328 / 0.181** |
| Bricks049 (GT = 0) | 0.140 / 0.0405 | **0.132 / 0.0359** | 0.150 / **0.0368** |
| AHT_rough_wood (GT = 0) | 0.069 / 0.0108 | **0.058 / 0.0081** | 0.113 / 0.0273 |

-31 % and -28 % metalness MAE on the two worst regions, and on bricks it spreads the spurious metal
into a lower-amplitude, quieter field (MSE improves while MAE worsens). It costs on the wood, and the
aggregate gets worse (holdout mean MSE 0.01822 vs 0.01637).

### 8.3 Coarse-scale metalness target: `descrcolour_mixw_sm` - rejected

Motivated by observation 5: supervise metalness against a 4x and 8x box-averaged target as well, so
metalness is asked to be constant over a region.

| metalness MAE / MSE | `+mixw` | `+coarse 0.5` |
|---|---|---|
| AA3_cauldron | **0.235 / 0.097** | 0.270 / 0.114 |
| AHM_Lantern_01_brass | 0.328 / 0.181 | **0.259 / 0.122** |
| Bricks049 | **0.150 / 0.0368** | 0.170 / 0.0494 |
| AHT_rough_wood | **0.113 / 0.0273** | 0.160 / 0.0442 |

It fixed the lantern further and hurt everything else, including the two uniform textures it was
designed for, and roughness degraded with it (0.0203 vs 0.0177) because the extra metalness gradient
competes for the shared trunk. Weight 1.5 behaves the same way. Rejected.

### 8.4 Metalness channel weight: rejected

`--w 1 1 2` on `descrcolour`: holdout mean MSE 0.01807 vs 0.01637. Rejected.

### 8.5 What this round establishes

No variant dominates. There are two axes:

* **balanced accuracy**: `descrcolour`, ~2 % better than `descrnet` on both seeds, same parameter
  bracket and same training cost. This is the ship candidate on the numbers.
* **correctness on mixed-metal assets**: `descrcolour_mixw` is decisively better on the cauldron and
  lantern (-28 % to -31 % metalness MAE) and worse elsewhere; adding the coarse target moves the win
  to the lantern and gives it back elsewhere.

Three cheap interventions (input chroma, sampling weights, coarse target) move the same failure
around rather than removing it, which is the useful negative result: the missing piece is not a
per-pixel training signal but a **region-level decision** - the GT metalness is piecewise constant and
no per-pixel model with these inputs produces a piecewise-constant field. That is where the next
effort should go, not into more augmentation or more loss shaping.

### 8.6 Two process failures worth recording

* I first rejected the mix-aware sampler on the aggregate alone, without opening its cauldron sheet,
  where it is the best of the three by a wide margin. Aggregate-first rejection was wrong here.
* I then read the bricks/wood speckle by *apparent brightness* against a black GT and concluded
  `mixw` was louder everywhere. Per-pixel error on the same sheets shows it is quieter in MSE on
  bricks. Same error in a new costume: comparing an impression instead of comparing to the GT.
* A tool call was interrupted mid-rebuild and left the descriptor pool half-written; one run then
  trained on a pool whose last 100k rows were zeros. Caught by a 3.7x roughness regression and by
  checking the tail of the memmap, not by the monitor. `build_pool.py` now reports completion and the
  numbers in this section all come from the rebuilt pool; the affected run was deleted.

'''

p.write_text(s[:start] + NEW + s[end:])
print("rewrote section 8")
