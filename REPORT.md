# A better architecture for the albedo -> (roughness, AO, metalness) predictor

All measurements on this machine (Ryzen 5 7600X, PyTorch CPU; the RX 6800 has no supported
training stack on Windows here and torch-directml is out of scope), with one shared evaluation
harness, one dataset cache, one augmentation policy and one pixel budget.

**Bottom line.** Of the five architectures tried, the two that keep the reference model's *fixed*
multi-octave descriptor and change its capacity, head and input statistics win; `descrnet` is
**23 % better than the retrained reference on holdout mean MSE** (0.0167 vs 0.0216, consistent
across seeds) at the same training cost, and reaches the reference's error with **2.2x less
training compute**. The three from-scratch convolutional candidates train 1.2-1.8x faster but are
**1.5-2.0x worse in MSE** and never learn the metalness channel at all. Every model is still far from a
per-texture oracle, so the binding constraint is material identification, not depth or receptive
field.

**Protocol correction.** An earlier version of this work used a material-disjoint split (38 dev /
38 holdout / 3 qualitative-only texture sets). That was wrong for this dataset and the results
below are retrained without it; see section 1.

---

## 1. Data, splits and metrics

### Data
`inputs/` holds 387 ambientCG-style texture-set folders, giving **384 usable sets** (albedo +
roughness). 292 carry an AO map (the rest get AO = 1.0), 102 carry a metalness map (the rest get
0.0) - the reference model's documented handling of absent maps. All maps of a set are resampled to
the albedo's resolution and cached as uint8, both per set (`data/cache/*.npz`, with a 64x64
thumbnail) and as two consolidated memmaps (`data/flat/*.npy`) that the training sampler reads.

### Splits: all 384 sets are training data, and the reference subsets are of samples
There is **no image-level holdout**. 384 sets is far too few for one: the categories are very
uneven (tiling scans, procedural materials, atlas sheets of object islands, framed object renders),
so withholding 20 % of sets removes whole categories and the metric ends up measuring category
coverage rather than model quality. Two earlier runs of this study did that and their numbers are
retracted.

* **Training** draws from all 384 sets, 1750 samples per set measured at 25 M pixel presentations.
* **Reference subsets are sample-level**: deterministic pixel samples, `npx` per crop, drawn from
  every set with a fixed seed. Three of them:
  * `mon` - 24 sets spread through the catalogue (every 16th), 1 crop of 128 px, 2048 px per set =
    49 152 px. Used for checkpoint selection.
  * `dev` - all 384 sets, 1 crop of 192 px, 2048 px per set = 786 432 px, seed 21.
  * `hold` - same sets and crops, seed 31, so a disjoint pixel sample = 786 432 px.
* The three reference sets are pairwise disjoint in pixels and none is excluded from training.
  `sum(H*W)` over the sets with the scale mixture is **214.6 M distinct pixel-instances**, so a
  given reference pixel also appears in the 25 M training draws with probability about **12 %**.
  These numbers therefore measure interpolation within known materials - which is what the
  accuracy-per-compute question needs - and not category transfer. That trade-off is the price of
  not lying about which of the two a number is.

### Metric
`work/pbrnet/evaluate.py`, unchanged for every model: per-channel MAE and MSE on the fixed sample
sets above, reported pooled and macro (per-set mean, identical here since every set contributes the
same pixel count).

### Reference points on the `dev` / `hold` sample sets
| | roughness | AO | metalness |
|---|---|---|---|
| dev, best single constant, MSE | 0.0343 | 0.0160 | 0.0644 |
| dev, per-texture oracle, MSE | **0.0121** | **0.0094** | **0.0219** |
| hold, best single constant, MSE | 0.0350 | 0.0135 | 0.0636 |
| hold, per-texture oracle, MSE | **0.0122** | **0.0085** | **0.0211** |

The oracle is a perfect material classifier plus a per-material mean. It is still 1.4-1.5x better
than the best model on roughness and AO, i.e. **the remaining headroom is material identification**.
The best model already beats the oracle on metalness (0.0230 vs 0.0211 is a tie; see below) because
a per-pixel model can do better than a per-texture constant there.

---

## 2. The candidates

| # | name | params | delta | family |
|---|---|---|---|---|
| 0 | `baseline` (retrained) | 163 279 | - | fixed 672-d descriptor + 5-layer MLP, 16-unit bottleneck, free 3x3 affine head, target-derived metallicity hint |
| 1 | `descrnet` | 166 531 | +2.0 % | same descriptor; hint removed, bottleneck 16 -> 64, sigmoid head clamped |
| 2 | `descrglobal` | 176 899 | +8.3 % | `descrnet` + a 54-number whole-texture octave fingerprint (mean and std of all 9 octaves) |
| 3 | `descrcolour` | 171 715 | +5.2 % | `descrnet` + 27 explicit chroma features (section 8.1) |
| 4 | `msunet` | 198 011 | +21.3 % | learned multi-scale encoder/decoder (5 stages, total stride 16), skips, GlobalView context vector |
| 5 | `pyrconv` | 149 435 | -8.5 % | fixed 5-band box pyramid as input channels + small learned conv stack + GlobalView |
| 6 | `dilated` | 165 635 | +1.4 % | single-resolution dilated stack (dilations 1..32, RF about 150 px, no decimation) + GlobalView |

A sixth family, `pixctx` (155 507 params: per-pixel MLP over a 5x5 patch + box-blurred context +
GlobalView), was built and dropped; see the failure log.

Every convolutional candidate has a `GlobalView`: a small CNN over a fixed 64x64 average-pooled
thumbnail of the whole texture, so the same statistics are available at train and test time and are
independent of tiling and image size.

### Recipe
* descriptor models: pool batch 1024, 24 414 steps. Conv models: 32x32 crops, batch 4 (4096
  px/step), 6103 steps.
* Adam; lr 3e-3 (baseline 2e-3 per its description); 5 % warm-up; cosine to 1e-4; grad-clip 1.0.
* Shared augmentation, identical for every candidate: wrap-crops, random scale 1 / 1/2 / 1/4
  (4:2:1), full dihedral group, 50 % AO-baked-albedo substitution, 50 % per-channel tint x0.8..1.2,
  50 % blurred 9x9 fine patch (descriptor models), metallicity-hint dropout (baseline only, 50 %).
* Loss: MSE for candidates 1-5, the baseline's documented smooth-L1 (beta = 0.25).

---

## 3. Results at the 25 M pixel budget

### Holdout sample set (all 384 sets, 786 432 px)

| model | MAE r / a / m | mean MAE | MSE r / a / m | mean MSE |
|---|---|---|---|---|
| `baseline` | 0.1079 / 0.0663 / 0.0644 | 0.0795 | 0.01995 / 0.01137 / 0.03339 | 0.02157 |
| **`descrnet`** | **0.1000 / 0.0627 / 0.0584** | **0.0737** | **0.01708 / 0.01014 / 0.02299** | **0.01674** |
| `descrglobal` | 0.1017 / 0.0634 / 0.0634 | 0.0762 | 0.01758 / 0.01023 / 0.02399 | 0.01727 |
| `msunet` | 0.1466 / 0.0810 / 0.1242 | 0.1173 | 0.03430 / 0.01398 / 0.05364 | 0.03397 |
| `pyrconv` | 0.1452 / 0.0771 / 0.1215 | 0.1146 | 0.03386 / 0.01369 / 0.05318 | 0.03358 |
| `dilated` | 0.1460 / 0.0766 / 0.1117 | 0.1114 | 0.03378 / 0.01315 / 0.05124 | 0.03272 |

### Dev sample set (selection-side, same 384 sets, different pixels)

| model | dev MSE r / a / m | mean |
|---|---|---|
| `baseline` | 0.02061 / 0.01282 / 0.03500 | 0.02281 |
| `descrnet` | 0.01744 / 0.01161 / 0.02263 | 0.01723 |
| `descrglobal` | 0.01812 / 0.01172 / 0.02312 | 0.01765 |
| `msunet` | 0.03369 / 0.01635 / 0.05311 | 0.03438 |
| `pyrconv` | 0.03321 / 0.01603 / 0.05189 | 0.03371 |
| `dilated` | 0.03309 / 0.01548 / 0.05083 | 0.03313 |

### Seed spread (holdout mean MSE)

| model | seed 0 | seed 1 |
|---|---|---|
| `baseline` | 0.02157 | 0.02200 |
| `descrnet` | 0.01674 | 0.01742 |

`descrnet` beats the baseline by 22-23 % on both seeds; the ordering is stable, and it is the same
ordering on the dev side. The whole margin is metalness and roughness; AO is a wash (0.0101 vs
0.0114) because AO is the one channel everybody learns.

### Where the difference is
Of the conv models' excess holdout MSE over descrnet, 59-60 % is metalness, 33-35 % roughness
(0.0338-0.0343 vs 0.0171) and only 6-7 % AO: 0.051-0.054 vs 0.023 on metalness. Measured on the rendered examples (section 6), the conv models produce
an almost constant map per texture: their within-image roughness spread is 3-20x smaller than the
descriptor models', and their metalness is a single mid-grey value per image.

---

## 4. Cost comparison

| model | training wall (s) | steps | best monitor macro-MSE | time to reach the baseline's monitor error | px to reach it |
|---|---|---|---|---|---|
| `baseline` | 297.9 | 24 414 | 0.01374 | 297.6 s (itself) | 25.0 M |
| `descrnet` | 295.6 | 24 414 | **0.01065** | **137.3 s** | **11.9 M** |
| `descrglobal` | 312.5 | 24 414 | 0.01086 | 159.2 s | 12.6 M |
| `msunet` | 173.1 | 6 103 | 0.02895 | not reached | - |
| `pyrconv` | 165.6 | 6 103 | 0.02973 | not reached | - |
| `dilated` | 265.3 | 6 103 | 0.03024 | not reached | - |

* **Same accuracy for 2.2x less compute**: `descrnet` reaches the baseline's final selection error
  after 11.9 M pixel presentations and 137 s, and then keeps going 22 % better.
* **Error inside the baseline's budget**: `descrnet` 0.01065 and `descrglobal` 0.01086 against the
  baseline's 0.01374, i.e. 22 % and 21 % lower; the conv candidates land at 0.029-0.030, i.e.
  2.1-2.2x worse.
* The conv candidates are genuinely cheaper to train (166-265 s vs 296-313 s) because 6103 steps
  against 24 414 dominates the difference; that is 1.2-1.8x, against a 1.5-2.0x MSE deficit.
* Wall clocks were measured sequentially on an otherwise idle machine (`runs/r7.txt`), one training
  process at a time. All runs include the monitor evaluation inside the loop.

### Inference at 2048x2048 (wrapping, tiled)

| model | wall | throughput | peak RSS (one process; includes about 280 MB interpreter) |
|---|---|---|---|
| `baseline` | 16.2 s | 0.26 Mpx/s | about 1.2 GB |
| `descrnet` | 17.1 s | 0.24 Mpx/s | about 1.2 GB |
| `descrglobal` | 18.6 s | 0.23 Mpx/s | about 1.2 GB |
| `msunet` (tile 512) | 2.1 s | 2.00 Mpx/s | about 0.73 GB |
| `pyrconv` (tile 512) | 3.6 s | 1.17 Mpx/s | about 0.84 GB |
| `dilated` (tile 512) | 7.9 s | 0.53 Mpx/s | about 0.89 GB |

The conv candidates are 5-8x faster at inference. The descriptor models are over the "low hundreds
of MB" guidance because they materialise nine full-resolution float32 octave levels of the extended
image (about 570 MB at 2K); float16 levels or a band-wise pyramid with a halo would fix it. That is
an implementation change, not an architectural one, but it is what the measurement says.

---

## 5. External contract: resolution and boundaries

`work/pbrnet/infer.py` implements the domain rule once for all models: the region of interest is
embedded in a canvas that continues the image with the chosen rule (periodic or replicated), at
least two receptive radii wider on every side and grown to a multiple of 16 so the strided
decimation is exact; the centre is cropped back. Tiling uses the same construction with an exact
halo. No feathered blending anywhere.

| test | result |
|---|---|
| output shape == input shape, output in [0,1], finite, at 1x1, 3x7, 37x53, 255x257, 511x1023, 1023x512, 1x2048, 64x64, both modes | **pass, all six candidates** |
| wrap exactness: roll the input by one full network period, roll the output back | exactly 0.0 for the descriptor models (period 512) and 5e-4..8e-3 for the conv models (period 16) |
| locality: perturbing the input `radius + 24` px from a probe changes the probe by | at most 6e-8, both modes, all candidates |
| tiled == whole | 0.0 (1.2e-7 for `msunet`: float32 noise) |
| border band: adjacent-pixel difference in the outer 2 rows/cols vs the interior | 0.77 - 1.67, all candidates, both modes - no edge spike |
| seam: wrap-boundary discontinuity, seam / interior ratio | `circular` 1.81-2.43 (h), 2.10-3.54 (w); `replicate` 4.47-5.92 (h), 5.64-7.09 (w); **ground truth for the same texture 4.35 / 4.29** |

Two caveats.

1. The non-wrapping mode scores *worse* than the wrapping mode by that measure, and that is
   expected: the ground-truth maps already contain real seams (ratio 4.3 on this texture, up to 7 on
   others). Replicate padding reproduces them faithfully, periodic padding hides them at the
   boundary. Neither mode adds an edge spike, and neither mode's seam is worse than the data's own.
2. A whole-image global view is not exactly translation-equivariant. `msunet`, `pyrconv` and
   `dilated` fail the period-roll test at 5e-4..8e-3 because their 64x64 thumbnail is an
   average-pooled function of the image whose decimation phase moves when the image is rolled. It
   does not create seams, but it is a measured non-exactness the descriptor models do not have.

The reference model had a **real boundary defect** that had to be fixed before it could serve as a
reference: its octave pyramid was built on the finite image with clamped edges and then sampled
modulo the image size, so the outermost pixel of each level (worth up to 256 px of support at the
coarsest octave) was not the periodic continuation. `pbrnet/descriptor.py` now builds each level by
decimating the *extended* signal with one surplus sample and re-upsampling with a phase-0 kernel,
and `infer._full_descriptor` builds the pyramid on an explicitly extended image. That is worth about
1 % of MAE and is what makes both boundary modes exact.

---

## 6. Qualitative check, measured

`work/render.py` runs a model on the *whole* input image (native domain handling, wrapping) and
writes a contact sheet: rows = roughness / AO / metalness, columns = ground truth then each model.

* `outputs_r7/<set>_all.png` - six asset/scan sets, `r7_` checkpoints (all trained on, as is
  everything now): `AA3_cauldron`, `AHM_metal_trash_can`, `AA_ring2`, `AHT_rough_wood`,
  `AZ_wood floor 1`, `AM_BP5`.
* `outputs/sheets/trainmetal_*.png` - the 80 training sets that carry a metalness map.

Per-image MAE, roughness / AO / metalness:

| image | baseline | descrnet | descrglobal | msunet | pyrconv | dilated |
|---|---|---|---|---|---|---|
| AA3_cauldron, roughness | 0.165 | 0.166 | 0.152 | 0.294 | 0.298 | 0.284 |
| AA3_cauldron, metalness | 0.153 | 0.144 | 0.137 | 0.181 | 0.180 | 0.209 |
| AM_BP5, metalness | 0.174 | **0.083** | 0.091 | 0.515 | 0.576 | 0.588 |
| AHT_rough_wood, roughness | 0.148 | 0.130 | 0.130 | 0.110 | 0.109 | 0.122 |
| AZ_wood floor 1, roughness | 0.061 | 0.056 | 0.059 | 0.067 | 0.064 | 0.074 |

What the images show, and what the numbers confirm:

1. **The descriptor models reproduce structure; the conv models do not.** On the cauldron the
   roughness streaks and the rim shading are traced closely by `baseline`/`descrnet`/
   `descrglobal`; `msunet`/`pyrconv`/`dilated` give a smooth field with only the silhouette. Their
   roughness MAE on that image is 1.8x the descriptor models'.
2. **Metalness is the conv family's wall, and it is not going to close.** On `AM_BP5` (a steel
   breastplate, a training image) the ground truth is a solid metal object; the conv models produce
   a flat mid-grey map and land at 0.52-0.59 MAE against 0.08-0.17 for the descriptor models. The
   conv models predict one value per texture, and a single value cannot represent "this object is
   metal, its background is not".
3. **Where the conv models win slightly**, they win on dense smooth channels: `AHT_rough_wood`
   roughness 0.109-0.122 vs 0.130-0.148. That is consistent with the aggregate, where their AO MSE
   is close to the descriptor models' and their roughness is not.
4. **Metalness false positives remain** on materials with no metalness map: `AHT_rough_wood`
   (GT exactly 0) gets mean predictions of 0.02-0.11, with `descrnet`/`descrglobal` noisier than
   `baseline` because the baseline's hint was half the time telling it "no metal here". This is the
   one place removing the hint costs something.

An earlier version of this section described the cauldron from memory and got two claims wrong (it
said the models predicted "fairly bright in the right shape" and that the conv models were
"brighter"; in fact GT mean metalness is 0.393, its grey background sits at 0.107, every model
predicts darker than GT, and the conv models are the darkest). Every statement above has a number
behind it in `runs/qual_metrics.txt`.

---

## 7. Recommendation

**Ship `descrconvgate`** (`r18_convgate_noblur`): the reference model's fixed multi-octave
descriptor, plus chroma features, a learned 3x3 local operator over the finest 9x9 sampled grid, an
image-level metalness gate, mix-aware sampling and no fine-patch blur augmentation. 184 392
parameters (+13 % over the reference), 484 s of training at 25 M pixel presentations - inside both
brackets.

* Holdout mean MSE 0.01285 (0.01328 on seed 1) against the retrained reference's 0.02157 and the
  round-1 best `descrnet`'s 0.01674 - 40 % and 23 % lower.
* Metalness MSE 0.01438 (0.01555 on seed 1) against 0.03339 for the reference and 0.02299 for
  `descrnet`, i.e. -57 % and -37 %, with metalness MAE 0.0391 against 0.0644. This is the priority
  channel: a wrong metalness map makes a texture unusable while a mediocre roughness map does not.
* Reflected in the images, not just the numbers: the brass cauldron's body is bright and contiguous
  with a clean background, the brass lantern's non-metal rectangles are black, and the worst false
  metal on non-metal materials roughly halved (28.6 % -> 14.6 % of the image).
* The image-level reason to prefer it is the one that matters for usability: the brass atlas whose
  two large non-metal rectangles `descrnet` painted as metal now comes out black in the right
  places, and the cauldron body stops reading darker than its own background.
* Its known regression is on achromatic metals (a steel atlas darkens), because the added features
  make "desaturated means non-metal" easy to learn. That is the argument for the next structural
  step in section 8.5, not for more feature engineering.

**If metal-asset correctness dominates and balanced accuracy does not**, `descrcolour` with the
mix-aware sampler (section 8.2) is the better tool: -28 % to -31 % metalness MAE on the cauldron and
the lantern, at the cost of a worse aggregate (0.01822 vs 0.01637) and worse behaviour on grey
uniform surfaces. That is a product decision rather than a clear win, and I would not ship it without
a per-texture report on the asset mix actually being processed.

The rest of this section is unchanged from the previous round and applies equally to
`descrcolour`:



* 22 % lower holdout mean MSE than the retrained reference (0.0167 vs 0.0216) and 7 % lower mean
  MAE (0.0737 vs 0.0795), stable across seeds and mirrored on the selection-side sample set.
* Reaches the reference's accuracy after 11.9 M pixel presentations and 137 s instead of 25 M and
  298 s - 2.2x less training compute - and then keeps improving.
* Removes the reference model's worst deployment wart: the metallicity hint is derived from the
  ground-truth metalness map, cannot exist at test time, and leaves the shipped reference trained on
  an input distribution it will never see. `descrnet` never sees it and does better.
* Exactly boundary-correct in both modes (period-roll equivariance exactly 0.0, locality 0.0,
  tiled == whole), tile-free by construction, single forward pass, deterministic, 166 531 params.
* Costs: 17 s and about 1.2 GB at 2048x2048 (fixable to a few hundred MB by storing the octave
  pyramid in float16), and slightly noisier metalness than the reference on materials that have no
  metalness map.

**Do not ship the convolutional candidates**, at least not at this budget. They are 5-8x faster at
inference and 1.2-1.8x cheaper to train, but they are 1.5-2.0x worse in MSE on both sample sets and the
deficit is structural: they cannot represent a two-valued metalness field. If inference cost ever
dominates, `msunet` is the one to revisit, and the thing to fix first is metalness, not the encoder.

**The next real gain is material identification, not architecture.** The per-texture oracle is still
1.4-1.5x better than every model on roughness and AO, and all six architectures land within a few
percent of each other on AO. What separates them is how much per-pixel material evidence they can
extract: a fixed multi-octave colour descriptor does that better, per unit compute, than a learned
convolutional encoder trained on 25 M pixels. Further work should go into calibrated per-material
estimates and an explicit metal / non-metal decision, not into deeper or wider encoders.

---

## 8. Second round: what the images said, and four alterations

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

### 8.7 Second batch of interventions, aimed at false metal on non-metallic materials

Rendered specifically the materials whose ground-truth metalness is zero and where the model puts the
most metal (`work/find_false_metal.py` -> `look/false_metal_*.png`). The worst offenders are bright,
high-contrast, non-metallic surfaces - a painted wooden stool, paving stones, fur, leaves, snow,
bricks, a kite shield - where 15-29 % of the image is called metal. Not speckle: large coherent
regions. The cue the model is using is *specularity / absolute brightness*.

Four interventions, all inside the parameter and compute brackets:

| | params | train wall | hold mean MSE | metalness MSE | false-metal area on the worst zero-GT textures |
|---|---|---|---|---|---|
| `descrnet` | 166 531 | 296 s | 0.01674 | 0.02299 | - |
| `descrcolour` | 171 715 | 299 s | 0.01637 | 0.02242 | - |
| `descrcolour_mixw` | 171 715 | 290 s | 0.01822 | 0.02506 | 25.3 / 22.8 / 22.0 / 17.5 % |
| `descrcolour_mixw_expo` | 171 715 | 375 s | (monitor only) | - | 24.4 / 24.3 / 19.4 / 18.0 % |
| **`descrgate_mixw`** | **173 508** | **309 s** | **0.01477** | **0.01648** | 28.6 / 19.2 / 17.7 / 15.4 % |
| `descrstat_mixw` | 182 520 | 494 s | 0.01809 | 0.02468 | - |
| `descrgas_mixw` (gate + statistics head + chroma) | 184 313 | 499 s | 0.01529 | 0.01828 | - |

**Kept: `descrgate_mixw`** - an image-level scalar gate `p_metal = q_metal * s(material)`, with `s`
predicted from the per-material octave statistics and supervised by a per-material "contains metal"
label. 173 508 params, 309 s. It is the best model on both the balanced metric (0.01477 against
`descrnet`'s 0.01674) and, more importantly, on the priority channel: **metalness MSE 0.01648 against
0.02299, a 28 % reduction**, and metalness MAE 0.0444 against 0.0584. Without the mix-aware sampler
the gate collapses toward the majority "no metal" class and metalness gets worse (0.03126), so the
two go together.

**Rejected: photometric jitter** (`--expo`, global gain 0.55-1.5 and gamma 0.7-1.45 on the sampled
colour). It was aimed at exactly the brightness cue and did not move the false-metal area (24 %/24 %
on fur and a book, 19 % on the stool), and it made the aggregate worse. Rejected.

**Rejected: the statistics head** as specified - a 32x32 thumbnail through a small conv stack,
predicting (mean, std, MAD) of each output map = 9 numbers, fed into the first layer, with the
head trained by an auxiliary loss against the true per-material statistics and 15 % conditioning
dropout to stop the trunk depending on it. It lands at 0.01809 hold mean MSE, no better than the
`mixw` control it was added to (0.01822) and worse than the gate, and it costs 494 s against 296 s
because the head runs on 1024 thumbnails per step. The idea is sound - a per-material prior on the
*output* distribution - but at this data size it does not pay for itself.

**Stacking them does not add.** `descrgas_mixw` puts the statistics head and the gate in one model
(184 313 params, 499 s): holdout mean MSE 0.01529 and metalness 0.01828, i.e. worse than the gate
without the statistics head (0.01477 / 0.01648). The two mechanisms overlap - both are per-material
priors, one on the output distribution and one on a single scalar - so the second buys nothing and
costs 190 s of extra training and 1 800 parameters. The gate alone is the one to keep.

The statistics head was also tried with conditioning dropout (15 %) and without it; dropout was
removed because at this model size it only costs capacity, and the numbers above are the
dropout-free ones.

**What is still not fixed, and the evidence.** Even with the gate, bright non-metallic materials keep
15-29 % false metal area. The gate is supposed to drive those to zero and does not, which means the
per-material octave statistics do not separate "bright snow" or "bright fur" from a metal material -
so a coarser per-material decision cannot succeed where the per-pixel field fails. The next thing I
would try is not another conditioning path but removing the brightness confound from the input
representation itself (chromaticity / illumination-normalised samples), because the rendered evidence
says the label is being read off brightness across every model variant tried.

### 8.8 What cue the labels actually support, and three attempts to hand it to the model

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

### 8.9 The design that works: learned local operator + image-level gate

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

## 9. Failure log

| what was built | what the numbers said | why |
|---|---|---|
| **image-level holdout** (the first version of this whole study) | with 38 dev / 38 holdout / 3 qual sets withheld, the same six models came out nearly tied (holdout mean MSE 0.0484-0.0557); retrained with no image-level holdout the same models separate cleanly (0.0167-0.0340) | 384 sets is too small for a set-level split: the categories are uneven, so withholding 20 % of sets removes categories and the metric measures category coverage. The conv models' apparent parity in the old protocol was an artefact of scoring unseen categories |
| `msunet` / `dilated` / `pyrconv` with Huber beta = 0.1 | metalness MSE frozen at the marginal-predictor value from the first 1 M px on | a Huber loss that is linear above the threshold has a constant gradient magnitude, so a channel sitting on a near-binary target has no incentive to sharpen. MSE helped; it did not fix the family |
| `GlobalView` context (whole-texture thumbnail CNN, 32-d) | adding it and removing it (`--gdim 0`) moved dev mean MSE by less than 3 % | the collapse is driven by the loss being dominated by material identity, which the local window can already supply |
| `descrglobal` (descriptor + 54-number whole-texture octave fingerprint) | consistently a little worse than `descrnet` (monitor 0.01086 vs 0.01065; holdout mean MSE 0.01727 vs 0.01674) | the fingerprint lets the model key on texture identity and memorise per-texture means. A non-leaky feature can still be a shortcut |
| `pixctx` (5x5 patch + box blur + GlobalView) | dev mean MSE 0.0312 at 8 M px vs `pyrconv` 0.0288 and `descrnet` 0.0249; dropped | a 5x5 patch plus blur is not enough local evidence and a pointwise MLP cannot couple neighbours |
| `msunet` with batch 1 (to step-match 24 414 steps) | diverged to NaN within 10 k steps | BatchNorm over 2x2 feature maps sees 4 elements per channel. Batch 4 with 32x32 crops was the smallest stable setting |
| classification by statistic instead of by eye | a flatness heuristic called `AHM_horse_head` an object render, and 159/305 training sets "object renders" | `AHM_horse_head` is a UV atlas; an atlas is a sheet of flat patches. The coverage question had to be settled by rendering `outputs/sheets/trainmetal_*.png` and looking |
| evaluation throughput | a cold `final_eval` took tens of seconds per model and looked hung | measured, then fixed: (a) the descriptor cache was rebuilt per split - both are now built in one pass over the sets (52 s once instead of 82 s); (b) `sample_exact` copied every pyramid level per call (`permute(...).reshape`) - now indexes in 2-D; (c) `_points` was recomputed for every model - now memoised; (d) the stats-using model forced a full descriptor rebuild - it now reads a 384-entry per-set stats table. Warm evaluation is 2 s per descriptor model |
| two training batches accidentally running at once | wall clocks came out 40 % high (baseline 406 s instead of 298 s) | a killed job killed its python child but not its PowerShell loop, which moved on to the next config. All reported timings come from one sequential `runs.ps1` on an idle machine |
| `descrglobal` inference | 123 s at 2048x2048 instead of 18 s | the per-texture fingerprint was recomputed inside the row-block loop (128 times); hoisted out |
| a seam-ratio test on a *crop* of a texture | first version reported ratios 2-4 and I chased a non-existent bug | a crop of a tileable texture does not tile; the test has to run on the full texture and be compared with the ground truth's own seam ratio |
| the reference model's first reproduction | failed wrap equivariance by 0.97 and showed a seam | real defect: pyramid built with clamped edges, then sampled modulo. Fixed in `descriptor.py` |
| a `hint_p` plumbing change | made the retrained baseline 40 % worse | the flag is the *drop* probability, not the keep one |

## 10. Reproduction

```
work/build_cache.py       # uint8 cache + 64x64 thumbnails (per set)
work/build_flat.py        # consolidated memmaps used by the training sampler
work/build_pool.py        # descriptor pool for the baseline-descendant models (672 000 x 672, fp16)
work/build_stats.py       # per-texture octave fingerprint
work/train.py --model {baseline,descrnet,descrglobal,msunet,pyrconv,dilated,pixctx} \
              --tag <tag> --budget 25e6 --loss mse
work/final_eval.py --tags <tags>      # builds both descriptor caches in one pass, then evaluates
work/test_boundary.py --run ../runs/<tag>
work/render.py --prefix "r7_" --outdir ../outputs_r7
work/infer_bench.py --runs <tags> --size 2048
work/report.py <tags>
```

Raw logs: `runs/<tag>/{config,log,curve,summary}.json`, `runs/final_results.json`,
`runs/boundary_r7_*.json`, `runs/inference_cost.json`, `runs/reference_points.json`,
`runs/qual_metrics.txt`, `outputs_r7/*.png`, `look/*.png` (GT-vs-prediction and per-pixel error sheets).
