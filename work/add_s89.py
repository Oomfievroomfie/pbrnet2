from pathlib import Path

p = Path(__file__).resolve().parent.parent / "REPORT.md"
s = p.read_text()

anchor = "## 9. Failure log"
NEW = '''### 8.9 The design that works: learned local operator + image-level gate

The two things that independently helped - the per-material gate (8.7) and a learned local operator
over the sampled grid - turned out to be orthogonal, and together they are the best model found.

**The local operator.** The descriptor model's structural gap versus the convolutional candidates is
that it has no weight-shared local operator: each of the 243 finest-octave numbers gets its own
first-layer weight, so "micro-textured" has to be re-learned at every grid position and for every
material. `descrconv` adds a two-layer 3x3 conv stack over the 9x9 sampled grid at the finest octave
(3->12->12 channels, BatchNorm, 1.7 k parameters, weights shared across the 9x9 positions) and feeds
back four things: the centre response of layer 1, the centre response of layer 2, the mean absolute
deviation of layer 1 from its centre (a *learned* texture-energy statistic) and the spatial mean of
layer 1. That is 48 numbers replacing nothing; the raw descriptor is still there.

This works where the hand-computed MAD features of 8.8 failed, and the reason is consistent: a conv
computes the deviation natively, whereas appending a pre-computed deviation to a linear first layer
does not give the network anything it can use.

**Combining it with the gate** (`descrconvgate` = chroma + mix-aware sampling + no fine-patch blur +
local operator + per-material gate, 184 392 parameters):

| holdout mean MSE | r | a | m | mean | metal MAE |
|---|---|---|---|---|---|
| retrained reference (`baseline`) | 0.01995 | 0.01137 | 0.03339 | 0.02157 | 0.0644 |
| `descrnet` (round 1 best) | 0.01708 | 0.01014 | 0.02299 | 0.01674 | 0.0584 |
| `descrcolour` | 0.01662 | 0.01006 | 0.02242 | 0.01637 | 0.0579 |
| `descrgate_mixw` | 0.01664 | 0.01029 | 0.01648 | 0.01477 | 0.0444 |
| `descrconv_noblur` (operator only) | 0.01511 | 0.00989 | 0.01821 | 0.01474 | 0.0522 |
| **`descrconvgate_noblur`** | **0.01457** | **0.00959** | **0.01438** | **0.01285** | **0.0391** |
| `descrconvgate` (blur augmentation on) | 0.01527 | 0.00991 | 0.01559 | 0.01359 | 0.0432 |

Against the retrained reference: mean MSE -40 %, metalness MSE -57 %, metalness MAE -39 %. Against
the round-1 best (`descrnet`): -23 % and -37 %. Seed 1 gives 0.01328 mean and 0.01555 metalness, so
the ordering is stable.

**The false-metal failure improved too**, for the first time in this study. Worst-case area of metal
on textures whose ground truth is zero:

| model | worst four zero-GT textures |
|---|---|
| `descrcolour_mixw` | 25.3 / 22.8 / 22.0 / 17.5 % |
| `descrconv_noblur` | 35.2 / 21.5 / 20.0 / 18.1 % |
| `descrgate_mixw` | 28.6 / 19.2 / 17.7 / 15.4 % |
| **`descrconvgate_noblur`** | **14.6 / 14.3 / 13.8 / 12.0 %** |

roughly halved against the best previous, and the rendered sheet shows it as dim, sparse speckle
rather than solid bright regions.

**Visually** (`look/AA3_cauldron_metalness_cmp.png`, `look/AHM_Lantern_01_brass_metalness_cmp.png`):
the brass cauldron body is brighter and contiguous across the whole body with a cleaner background,
and the lantern's brass sheet is closer to the ground-truth white with crisper black rectangles -
the two regional-polarity failures from section 8 are the closest to correct of anything produced in
this study.

**Costs.** Training 484 s against 296 s for `descrnet` (1.6x, same order of magnitude and well under
the hour). Inference at 2048x2048: 29.4 s and 1.36 GB against 16.6 s and 1.21 GB, the extra time being
the per-pixel 3x3 convs over the descriptor grid. The local operator acts on the sampled descriptor
grid, not on the image, so it adds no domain handling: the external contract is unchanged and the
boundary tests pass identically (period-roll equivariance exact, locality 0.0, tiled == whole 0.0,
seam ratios at the ground truth's own level).

**What each part is worth**, from the lineage above: the strategy that worked was to stop adding
hand-made input features and instead give the network a *layer* that computes the statistic the labels
say matters, plus a per-material scalar gate for the question the per-pixel model cannot represent.
Every hand-made feature attempt (chroma apart, +2 %; texture MADs, -65 %) and every loss-shaping
attempt (channel weight, coarse target, Huber/beta, BCE) was worth less than those two structural
changes.

'''
s = s[: s.index(anchor)] + NEW + s[s.index(anchor) :]
p.write_text(s)
print("added section 8.9")
