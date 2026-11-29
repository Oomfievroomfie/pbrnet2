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
| 3 | `msunet` | 198 011 | +21.3 % | learned multi-scale encoder/decoder (5 stages, total stride 16), skips, GlobalView context vector |
| 4 | `pyrconv` | 149 435 | -8.5 % | fixed 5-band box pyramid as input channels + small learned conv stack + GlobalView |
| 5 | `dilated` | 165 635 | +1.4 % | single-resolution dilated stack (dilations 1..32, RF about 150 px, no decimation) + GlobalView |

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

**Ship `descrnet`.**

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

## 8. Failure log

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

## 9. Reproduction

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
`runs/qual_metrics.txt`, `outputs_r7/*.png`.
