# Per-pixel PBR map prediction from albedo colour — model description

This document describes a *working but not great* model. It is written in conventional
machine-learning terms and deliberately omits implementation/library details, so it can be
used as a baseline description when designing a better one.

---

## 1. Task

Given only the **base-colour (albedo) image** of a material, predict three co-located
grayscale maps at full resolution:

| Output index | Map | Range |
|---|---|---|
| 0 | Roughness | 0–1 |
| 1 | Ambient occlusion | 0–1 |
| 2 | Metalness | 0–1 |

The three targets are **not recoverable from albedo in principle**: the same brown pixels can
be polished wood, rusted steel, or painted plaster. The model therefore learns a *conditional
mean* — an average over everything in the training set that looks like the input. Every
"failure" below is downstream of this fundamental ambiguity, but the architecture also leaves
a lot of accuracy on the table.

Input is a single image of arbitrary resolution. Output is three same-size maps. There is no
second stage, no post-processing, no consistency model, no explicit use of position, normals,
height, or the identity of the material.

---

## 2. Overall structure

The model is a **per-pixel feed-forward regressor on a fixed, hand-designed multi-octave
colour descriptor**. Concretely:

1. For each output pixel, extract a 672-number descriptor from the albedo image: one global
   scalar plus local colour samples on a 9-level Gaussian-ish pyramid (section 3).
2. Push that vector through a 5-layer, fully connected network (672 → 192 → 128 → 64 → 16 → 3)
   with leaky rectifiers and a sigmoid.
3. Apply one final free 3×3 linear map (identity-initialised) to the three sigmoid outputs.
4. Clamp to [0, 1] at inference.

So the "feature extractor" is *not learned*: it is a hand-built filter bank of raw RGB samples
at nine spatial scales. The learned part is a small MLP that maps those samples to three
numbers. In structural terms this is closer to a generalised-linear pixel model / boosted
pixel classifier than to a modern image-to-image network: no convolution, no weight sharing
across space, no encoder–decoder, no downsampling of learned features, and no interaction
between neighbouring outputs. Total learned parameters: **163,279** (the first layer alone is
129,216 of them, 79 % of the model).

Because every pixel is computed independently and identically, the model is exactly
shift-equivariant (up to edge handling), resolution-independent, and trivially parallel.

---

## 3. Input descriptor (672 numbers per pixel)

All levels are sampled from the **same full-resolution pixel coordinate** (y, x): each octave
is a bilinearly low-passed and re-upsampled copy of the image, so a "pixel" at every level
means the same thing spatially. Border replication is used, so the descriptor is defined at
image edges.

| Slot | Contents | Width |
|---|---|---|
| 0–2 | Global "metallicity hint" — one scalar replicated 3× (see §6) | 3 |
| 3–245 | 9×9 grid, step 1 px | 243 |
| 246–392 | 7×7 grid, step 2 px | 147 |
| 393–467 | 5×5 grid, step 4 px | 75 |
| 468–515 | 4×4 grid, step 8 px | 48 |
| 516–563 | 4×4 grid, step 16 px | 48 |
| 564–590 | 3×3 grid, step 32 px | 27 |
| 591–617 | 3×3 grid, step 64 px | 27 |
| 618–644 | 3×3 grid, step 128 px | 27 |
| 645–671 | 3×3 grid, step 256 px | 27 |
| | **total** | **672** |

Spatial footprint of each level, in full-resolution pixels relative to the centre:

| Step | Extent |
|---|---|
| 1 | ±4 |
| 2 | ±6 |
| 4 | ±8 |
| 8 | −8 … +16 |
| 16 | −16 … +32 |
| 32 | ±32 |
| 64 | ±64 |
| 128 | ±128 |
| 256 | ±256 |

Quirks worth knowing:

* The two 4×4 grids are **not centred**: they bracket the pixel with one sample above/left and
  two below/right. Every other level is centred.
* The effective receptive field is ~513×513 px, but at the coarsest octave that field is
  represented by only 9 samples (27 numbers). Whole-image context is therefore extremely
  sparse — the model sees "a few distant colours", not a global summary of the texture.
* The descriptor is not rotation- or phase-invariant; a rotated copy of a texture gives a
  different input vector. Training-time 90° rotations/flips are supported but only partially
  compensate.
* Nothing tells the network the local *scale* of the material (texel density), the image size,
  or the material class.

---

## 4. Network

### 4.1 Layer stack

| # | Layer | Output | Nonlinearity | Parameters |
|---|---|---|---|---|
| 1 | fully connected 672→192 | 192 | leaky rectifier, slope 0.1 | 129,216 |
| 2 | fully connected 192→128 | 128 | leaky rectifier, slope 0.1 | 24,704 |
| 3 | fully connected 128→64 | 64 | leaky rectifier, slope 0.1 | 8,256 |
| 4 | fully connected 64→16 | 16 | leaky rectifier, slope 0.1 | 1,040 |
| 5 | fully connected 16→3 | 3 | sigmoid | 51 |
| 6 | fully connected 3→3, identity-initialised | 3 | — (clamped to [0,1] at inference) | 12 |
| | | | **total** | **163,279** |

No bias-free layers, no normalisation, no dropout, no residual connection, no attention.
The bottleneck is 16 units: the entire mapping from a 672-number descriptor to a material
estimate must pass through a 16-dimensional code.

### 4.2 Output parameterisation

Layer 5's sigmoid confines predictions to (0, 1), which matches the target range. Layer 6 is a
free 3×3 affine map initialised to the identity, so in principle it can decorrelate or rescale
the channels; in practice, trained from an identity start, it behaves as a learned per-channel
affine recalibration and can push outputs slightly outside [0, 1] (hence the inference clamp).
The design is a little odd: the model's "probabilistic" sigmoid output is not the value that is
reported.

### 4.3 What this architecture can and cannot express

* **Can**: any smooth function of the colour statistics within a ±256 px window *if* that
  function is well approximated by a 16-dimensional code and a composition of global affine
  maps on raw pixel values.
* **Cannot**: detect edges/corners/structures in a shift-invariant way beyond what a fixed
  3×3/5×5/7×7/9×9 grid of raw samples implies (there is no weight sharing that would let a
  single "edge detector" be reused across the image); relate one output pixel to another
  (no smoothing of the prediction field); adapt to material scale; or represent uncertainty.

---

## 5. Training recipe

* **Data**: 385 texture sets; for each set, 1,000 random pixel locations at native
  resolution, 500 at half resolution and 250 at quarter resolution → **673,750 training
  examples** of (672-vector, 3 targets). Targets are the raw value of each ground-truth map at
  the sampled pixel (no filtering, no averaging).
* **Split**: 90 / 10 train/validation by random example, not by texture set — so validation
  shares materials with training. The reported validation error is therefore optimistic and
  measures interpolation within known materials, not generalisation to unseen ones.
* **Objective**: smooth-L1 on the three channels (quadratic below 0.25, linear above), i.e.
  robust but essentially an L1 fit; predictions are not clamped inside the loss.
  Validation is monitored with plain mean-squared error and mean absolute error.
* **Optimiser**: Adam, learning rate 2e-3, no weight decay (the flag exists but is not wired
  in), gradient-norm clipping at 1.0, mini-batches of 1,024 examples, 40 epochs
  (≈ 24.3 M example presentations, ≈ 36 epochs over the data).
* **Schedule**: cosine-shaped decay from 2e-3 down to 3.3 % of that, with an exponential
  (not linear) interpolation between the two endpoints.
* **Input augmentation implemented**:
  * metallicity hint replaced with the neutral value 0.5 with probability 0.5 (see §6);
  * 50 % chance of substituting the albedo by "AO-baked albedo" (albedo × AO), to make the
    model robust to inputs that already contain baked shading;
  * 50 % chance of substituting the fine 9×9 patch by a Gaussian-blurred copy (radius 1.3 px);
  * optional random 90°/180°/270° rotation and/or horizontal flip, applied consistently to all
    nine patches of a sample;
  * optional independent per-channel tint (×0.8–1.2) to decorrelate absolute colour from
    material;
  * optional multi-resolution sampling (definitely used in the shipped dataset, per the
    sample count arithmetic above).
* **Checkpointing**: keep the weights with the best validation MSE.

The recipe is sane but modest: no learning-rate warm-up, no normalisation of inputs or targets,
no per-channel loss weighting, no curriculum, no ensembling, no cross-validation over
texture sets, and a validation split that leaks materials.

---

## 6. The metallicity hint (a human-controlled input)

This is one of the model's most important features. It is a **human-controlled input**: one of the values the
network is fed, whose value the human sets, so that when the network guesses wrong about metallicity the human
can tell it so. At dataset-build time a single scalar is computed from
the **ground-truth metalness map** of the whole texture:

* mean < 0.02 -> 0.0
* mean > 0.10 -> 1.0
* otherwise rescaled linearly between the two

That scalar is replicated three times and placed at the front of the descriptor. It is not decoration: it is
the input the human steers, and it defines the two usage patterns the model exists to serve.

* **0.5 is the neutral default** - bulk processing, where the pixels decide everything. At 0.5 the hint
  carries no instance information and the model is a pure albedo-to-maps predictor.
* **0.0 and 1.0 are an operator's assertion** - re-processing an individual material where the image itself
  misled the model ("looks like fur, is copper wire brush"; "looks like steel, is plastic"). An assertion at
  0 or 1 should dominate the image-level decision while the network still supplies the structure.

**The hint is overridden to 0.5 with probability 0.5 during training on purpose.** The model is *supposed*
to be default-0.5-tolerant: the bulk path is the common one, so it must be as good at 0.5 as the ends are at
their end, and this override is what trains that. Training therefore exercises all three regimes, which is
the intended input distribution of a human-controlled input.

The thresholds are the mapping from mean metalness to the control value, documented so that the hint a
dataset produces is reproducible.

## 7. Inference

For each pixel: build the 672-number descriptor by sampling the nine pyramid levels at the
centre, run the network, clamp to [0, 1]. Pixels are processed in fixed-size batches of rows;
predictions are written out as three separate grayscale maps or packed into a single RGB
texture (either ORM: R = AO, G = roughness, B = metalness, or MRO: R = metalness,
G = roughness, B = AO).

There is no tiling seam problem (each pixel is independent), no test-time augmentation, no
smoothing, no multi-pass refinement, and no use of the rest of the predicted map.

The boundary rule belongs to the sampler, not to the network: the model carries no positional
or size-dependent parameters, so non-wrapping output is produced by replicating the border, and
an *exactly* wrapping result is produced with the same weights by extending the input
periodically before the octave pyramid is built (or by taking sample coordinates modulo the
image size). Periodic extension costs extra inference proportional to the extended area,
because every octave has to be rebuilt over it.

---

## 8. Assessment: what works, what is left on the table

**Works / useful properties**

* Small (≈ 163 k parameters), fast, deterministic, and resolution-independent.
* Exactly equivalent to a fixed feature transform plus a small MLP, so it is easy to
  re-implement, inspect, and ship anywhere.
* The pyramid descriptor captures enough local colour statistics that flat, uniform-ish
  materials (stone, wood, fabric, plaster) get plausible roughness/AO; metalness is mostly
  driven by the hint or by strong colour cues.
* Robust to global exposure/white-balance shifts to the extent the tint augmentation covered
  them.

**Systematic weaknesses (each is a concrete place to improve)**

1. **Fixed, unlearned representation.** 79 % of the parameters are spent on a dense first layer
   over raw RGB samples. There is no shared, re-usable local operator (edge/blob/texture
   detector), so the capacity per "feature" is very low.
2. **No learned spatial context.** The only global context is 108 numbers from four coarse
   samples; the network cannot represent "this whole image is brushed metal" as a feature, and
   the 16-unit bottleneck is far too narrow to encode material class plus scale plus lighting.
3. **Independent per-pixel decisions.** Outputs have no spatial coupling beyond the input
   window, so predictions are speckled: adjacent pixels can disagree, and there is no mechanism
   (smoothing, CRF, second stage, joint decoding) to enforce piecewise-constant or
   edge-preserving structure. High-frequency texture noise in the albedo turns directly into
   output noise.
4. **Ill-posedness is not modelled.** A conditional mean is produced silently. There is no
   uncertainty estimate, no sampling, no multi-hypothesis output, and no way for a user to say
   "assume this is metal".
5. **Label noise in the hardest channels.** Missing AO maps are replaced by 1.0 and missing
   metalness maps by 0.0, so the model is trained to output "no occlusion / not metal" for
   whole materials. Metalness in particular is near-binary in the data yet is regressed with
   the same continuous L1 loss as roughness.
6. **The hint must be exercised in all three regimes.** Its value is computed from the material's metalness map at build time, so
   the recipe has to keep both the 50 % override to 0.5 and the 0/1 assertion cases in the mix (§6); a
   variant that drops the hint loses the manual override path the tool exists for.
7. **Loss treats all three maps identically** in raw [0, 1] space, ignoring that AO is mostly
   ≈ 1 and metalness is mostly ≈ 0 — the gradient is dominated by roughness.
8. **Validation leaks materials**, so "best epoch" selection and reported error overstate
   generalisation.
9. **Descriptor quirks**: uncentred 4×4 grids; no rotation invariance; redundant overlapping
   samples; hard 1-scale sampling with no notion of texel density; nothing that would let the
   model distinguish "smooth at 1 px" from "smooth at 64 px" except through the fixed pyramid.
10. **Head design**: sigmoid followed by a free linear layer whose only reliable role is a
    per-channel affine correction; the clamp at inference is an admission that the unconstrained
    linear head is not properly constrained.

---

## 9. A previously attempted alternative

One earlier attempt replaced the descriptor-plus-MLP with a convolutional encoder–decoder:
nine strided stages from full resolution down to 1/256 at 64–128 channels, eight skip-connected
upsampling stages back, ≈ 890 k parameters, trained on 256×256 crops with one crop per
optimiser step, a sigmoid head and unweighted MSE.

It was abandoned. The one surviving output is a near-flat map at the per-channel mean
(metalness ≈ 0, roughness ≈ 0.55, AO ≈ 0.95) with a faint, low-contrast imprint of the shape —
the signature of a run that stopped at the marginal mean.

No logs survive, so the cause is unknown, and nothing about the outcome distinguishes the
architecture family from the way the run was set up. The setup did contain several ordinary
stall hazards, though: a 256-pixel crop through eight stride-2 stages leaves the deepest
feature map at 1×1, so all global context must pass through a single vector; a deep stack with
no normalisation or residual path starts slowly; one crop per step is a noisy gradient; and a
sigmoid output trained with unweighted MSE on targets concentrated near 0 and 1 can sit with
the gradient switched off. Any design that funnels global context through one vector, or that
combines a saturating head with an unbalanced target distribution, is exposed to the same
things. They are worth ruling out before concluding anything about a family.

---

## 10. Summary for a redesign

The working model is best described as *"a fixed multi-scale colour descriptor + a tiny MLP,
applied per pixel, with no learned spatial features and no spatial coupling."* It works
because the descriptor gives the MLP excellent local colour statistics and the problem is
partly learnable from statistics alone.

The obvious structural upgrades, in the language of the above description:

* learn the local operator instead of hand-specifying nine RGB grids, and share it across
  space so capacity goes into features rather than the first dense layer;
* keep the multi-scale pyramid, but as learned, anti-aliased features rather than fixed samples,
  and provide a *genuine* global summary to the network;
* add normalisation and residual paths so depth is trainable;
* couple neighbouring outputs (encoder–decoder, or an explicit refinement/smoothing stage) so
  the predicted maps are spatially coherent;
* handle the ill-posedness explicitly (per-channel weighting, a metalness classification or
  multimodal head, uncertainty, user-supplied material priors) instead of silently averaging;
* keep the metallicity hint as a human-controlled input (§6) and split validation by texture set so that
  generalisation is actually measured.
