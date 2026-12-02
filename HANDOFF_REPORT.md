# PBRNet2 audit handoff

> This is the external audit's own summary, kept as delivered. Its numbers have been rerun and are
> checked in REPORT.md section 8.32 (all five tables reproduce exactly), where the "12.9 %" headline is
> also qualified: it is a mean over 50 families whose median gets worse, and whose metalness component
> is carried by two materials. Read 8.32 before quoting this document.

The compact model reduced mean squared error by **12.9% on 50 held-out material families** compared with the direct 8x8 thumbnail control trained in this audit. The BP1/BP3 experiments traced memorization to the raw thumbnail input to the pixel network and the frozen nine-statistic prior. The compact model removes the direct input and reduces the prior's contribution to memorization through cross-fitting.

## What changed

- **Evaluation.** The old holdout sampled pixels from materials used in training, and the frozen prior had been fitted on the entire catalogue. Added a material-family split that groups named variants and exact decoded-albedo duplicates. The split contains 291 training, 57 validation, and 56 test materials, with 50 families in the test partition. BP1/BP3 stayed in training for the memorization probe. Both the frozen prior and pixel network used training labels only. Validation selected checkpoints. The test evaluator weights families equally and reports authored-map subsets separately.
- **Prior fitting.** Moved input and target normalization inside each cross-validation fold and replaced the old standard-deviation-based score with a comparison against the fold's training median. Added export of five fold-specific priors. During pixel training, each material receives its prior from a head fitted without its family. Inference uses one frozen head fitted on the full training partition.
- **Architecture.** Removed the raw thumbnail from the per-pixel network and kept it in the metalness gate. The pixel network still receives local descriptors and the nine predicted statistics. The compact model has 190,856 trainable weights and 6,857 learned frozen weights. The manual metalness hint remains available.
- **Data preparation.** Corrected 42 source filenames across 19 sets so the catalogue rebuilds all 404 materials. The pool builder now records each row's AO-bake flag when creating the row. Half- and quarter-scale baked thumbnails use the same order of operations as the descriptor pool. The prior fitter and pixel trainer share the photometric draw and clipping order. Nonlinear augmentation on precomputed box averages still approximates augmenting before pooling.
- **Training and inference.** Added a PyTorch trainer for CPU and ROCm, plus grouped evaluation and thumbnail-swap tools. Native and reduced-rate Python inference now use the same whole-image thumbnail. Checkpoints supply their own frozen head. Inference computes only the center output of the second local convolution when BatchNorm is frozen. The browser exporter can select the saved checkpoint explicitly.

## What the experiments showed

**Both thumbnail routes carried the canary.** I recovered the archived model from the weights embedded in its browser page. Swapping just the raw thumbnail with the same pixel inputs and nine statistics changed roughness by **0.376** and AO by **0.430** on average at 8,192 aligned BP1/BP3 background pixels. Fixing the summary across the two images left signed gaps of just -0.0004 and -0.0053.

With the direct thumbnail connection removed, the compact control still showed a full-summary swap response of **0.137 roughness / 0.314 AO** after 33.3 million training pixels. Cross-fitting reduced that to **0.007 / 0.009** at the same budget. The intervention establishes where the measured BP1/BP3 response came from. The armor crops still show weaker roughness detail and bright AO, so the small swap response alone says little about map quality.

**The original prior fit familiar materials much better than unseen families.** In the refit with the original regularization, prior MAE for per-image roughness and AO means rose from 0.070 / 0.043 in sample to 0.138 / 0.076 across held-out families. Raising the Adam L2 coefficient from 0.001 to 0.03 brought those held-out errors down to 0.108 / 0.062 and improved six of nine statistics. The three metalness-statistic errors increased. The full-network experiment established whether the trade-off was worthwhile.

### Held-out family results

Each row uses the checkpoint chosen on validation for that arm. The test used 2,048 native-resolution pixels per material at the neutral metalness hint.

| Model | Step | Roughness MSE | AO MSE | Metalness MSE | Mean MSE |
|---|---:|---:|---:|---:|---:|
| Constant training-family mean | | 0.02989 | 0.01319 | 0.06247 | 0.03519 |
| Direct 8x8 thumbnail control | 508 | 0.03451 | 0.01368 | 0.06248 | 0.03689 |
| Compact with ordinary prior | 127 | 0.03183 | 0.01259 | 0.06515 | 0.03653 |
| Compact with cross-fitted prior | 127 | 0.03239 | 0.01365 | 0.05941 | 0.03515 |
| Compact with regularized cross-fitted prior | 254 | 0.03075 | 0.01257 | 0.05304 | **0.03212** |

The selected model improved each channel against the direct control. Roughness still trailed the constant baseline. On the 14 test materials with authored metalness, metalness MSE fell from 0.2264 to 0.1921. On familiar training materials, the selected compact checkpoint had higher family MSE than the direct control, 0.02805 versus 0.02297. The held-out comparison uses one family split and one training seed. The paired 95% bootstrap interval over the 50 test families for the overall MSE change is [-0.01039, -0.00040].

## All-catalogue refits

Both refits used the selected recipe and all 404 public-domain materials. The 8.3-million-pixel version stops at step 254, the step chosen on validation. The 33.3-million-pixel version continues to step 1,017 on the same schedule. Their familiar-material family MSEs were **0.03278** and **0.02626**, respectively. The full-summary BP1/BP3 swap responses were **0.0008 / 0.0011** and **0.0162 / 0.0031**, in roughness / AO order. The held-out scores above belong to the development checkpoint trained on 291 materials.

### External metalness

The 45 supplied game textures were used for scoring only, at up to 8,192 identical native pixel coordinates per image across checkpoints. The archive provides reference metalness only.

| Checkpoint | Dielectric pixels predicted above 0.5 at neutral hint | Positive-map IoU at neutral hint | Positive-map IoU at manual hint 1 |
|---|---:|---:|---:|
| Archived 8x8 model | 4.66% | 0.076 | 0.166 |
| Compact, 8.3M pixels | 0.031% | 0.008 | 0.272 |
| Compact, 33.3M pixels | 4.99% | 0.078 | 0.403 |

The early refit suppressed false metal on dielectrics and missed most true metal at the neutral hint. The longer refit substantially improved overlap with the manual hint. Automatic metal selection remains weak.

Both browser exports matched PyTorch to about 0.00001 on a real 96x96 crop across both boundary modes and hints 0, 0.5, and 1. On the i7-8700K at six PyTorch threads, the longer refit took a median 2.58 seconds at 451x579 native resolution and 0.71 seconds with stride-2 prediction and interpolation.

| Artifact | Browser | Checkpoint |
|---|---|---|
| 33.3M-pixel refit | [Open demo](web/pbr_infer_compact404_33m.html) | [PyTorch weights](runs/pbrnet_compact404_33m/last.pt) |
| 8.3M-pixel refit | [Open demo](web/pbr_infer_compact404.html) | [PyTorch weights](runs/pbrnet_compact404/last.pt) |
| Selected development model | | [PyTorch weights](runs/grouped_prior8_reg_cv_s0/best.pt) |

Reproduction commands and detailed checks are in [REPORT.md section 8.31](REPORT.md#831-material-family-holdout-and-the-direct-thumbnail-route).
