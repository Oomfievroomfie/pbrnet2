# AGENTS.md - working rules for this repository

Rules only. Numbers, evidence and mechanisms belong in `REPORT.md`; each section below points at the
part of it that earned the rule. This file exists because the same handful of mistakes were made
repeatedly in one session - it is a checklist, not a lab notebook.

---

## 0. Data rules

* **`copyrighted_nocommit/` is test data only. Training on any file under it is strictly and
  categorically forbidden** - no run, no finetune, no calibration fit, no prior fitted from it, no
  "just for a diagnostic" pass that writes weights. It is someone else's copyrighted asset and it is the
  only untainted test set this study has; both reasons are independently disqualifying.
* **Nothing from `copyrighted_nocommit/` may be committed** (it is git-ignored; keep it that way), and
  nothing derived pixel-for-pixel from it either - report numbers and aggregate verdicts, keep the
  imagery out of the repository.
* Those samples may be *evaluated* on as often as you like: that is what they are for.

## 1. Look, then measure

* **Look at the output before reasoning about it, and again before defending a conclusion.** A
  full-resolution crop has repeatedly overturned a metric-based ranking. `REPORT.md` section 8.13.
* **Never describe a render from memory.** Re-open the file first. Section 9, failure log.
* **Never judge an output by its own statistics.** A per-pixel difference *between two images* is
  evidence; a statistic *of one image* is not. Section 8 and the failure log.
* **Contact sheets are downscaled and hide 1-2 px structure.** For detail render a small 1:1 crop,
  nearest-upscaled (`work/zoom_coarse.py`, `work/look_maps.py`).
* **A sign-coded difference pane beats eyeballing brightness** (`work/diffpane.py`).

## 2. ML fundamentals it is easy to forget while plumbing

* **A saturating activation at the bounds is a dead pixel.** `d out/d logit = p(1-p)` for a sigmoid;
  a binarised output histogram is a failure state, not confidence, even when the target is the
  constant it matches. Report the derivative at the model's own outputs and the dead fraction.
  Section 8.13, 8.14.
* **If 0 and 1 are required targets, use a head that reaches them with gradient.** Section 8.13.
* **The loss must see what the metric sees** (clamping only at inference teaches hedging). 8.13.
* **Changing the input distribution at inference is distribution shift, not a cheaper input.** 8.11.
* **A checkpoint error cannot distinguish "confident" from "stuck".** Read it with the saturation
  state and the pictures. 8.13.
* **Interpolating or striding the raw sample field of a per-pixel model is just changing the input
  image.** Thinning predicted pixels is a different thing and is an output-resolution decision. 8.11.
* **Match the mechanism to the failure**: a per-pixel model cannot express a whole-image property
  without a global input or a gate. Section 7, 8.5.
* **Profile before redesigning.** Cost split first, then change. 4, 8.11.
* **A weak signal must be weightable, not binding.** Priors that are right on average are wrong
  per-instance; entering them as constraints amplifies their noise. 8.15.
* **An augmentation is applied only if *every* input of the sample carries it.** Auxiliary inputs - a
  per-set statistics table, a prior head computed from it, the gate's input - are derived from the
  unaugmented material unless the augmentation is applied to them too, and a pair (augmented pixels,
  unaugmented summary) cannot occur at inference. Only ops that commute with the summary can be applied
  exactly: a *linear* colour map (per-channel tint, gain, saturation, hue rotation) commutes with a box
  pyramid's means and, given a covariance table, with its standard deviations; a *saturation at 1* (a clip)
  does not, and a power never does. If the summary cannot follow the op, either recompute it from the
  augmented sample or measure and report the mismatch - do not assume it away. 8.27.
* **A per-image summary can act as an identity channel.** Exchange summaries with pixel descriptors
  fixed to measure its influence. Measure generalisation on whole held-out families. Input consistency,
  representation capacity and the model's actual use of a summary are separate questions.
* **A global input must be values, never moments.** The per-set summary is an 8x8x3 box thumbnail
  (`data/thumb8.npy`): a small image, so the one per-pixel augmentation function the sampled colours get is
  applied to it directly. The 54-number statistics block (9 octave levels x per-channel mean and RMS) is
  **removed permanently** - it could not be augmented, it was rank 5 with 24 of its 54 columns duplicating
  the three means, and it is not to be revived in any form. Adding high-frequency summary data later is
  allowed and has cheap routes (e.g. a second thumbnail drawn by random single-point choice inside each box
  at batch-fill time); do that only if a measurement asks for it. 8.28.
* **Test a canary where only identity can answer.** In the black-void background the input is the same
  black for both images, so nothing local can say what the level should be, and the targets cross
  arbitrarily (BP1 0.600 / 0.727, BP3 0.990 / 0.311). Reproducing those levels there is reading identity:
  compare predicted against target level per image, never swap magnitudes or "the outputs look
  different" - differing outputs are expected, the albedos differ. The compact arm's background does
  differ (0.682 against 0.543) and points the wrong way; `th8_ship` reproduces both (0.607 / 0.987).
  Large sensitivity to the summary is not memorisation when it points the wrong way. 8.33.
* **The nine-number head stays.** `head9` maps the summary to the nine per-material output statistics and
  is deliberately kept, frozen, inside the model. Its input is the thumbnail; refit it whenever the input
  changes, because a head frozen against a different input is an untrained component and any comparison
  that leaves it frozen measures the mismatch, not the representation.
* **The AM_BP1/AM_BP3 pair is a memorisation canary.** The contrast variants have deliberately crossing
  targets. Read own and swapped maps per channel. Historical pixel-only holdout numbers measure fit on
  familiar materials. For generalisation, keep each family in one partition at every supervised stage,
  including the frozen statistics head. Read grouped errors per channel. Sections 8.27 and 8.31.
* **Aggregate numbers compare seeds, training lengths and additions of unique inputs - never
  augmentation strategies or architectures.** The canary is built so that a memorising model scores
  *better* on any pooled MSE/MAE, so a recipe comparison quoted on pooled error is quoting the canary's
  intended distortion. 8.27, 8.32.
* **A family-average is not a result until the median and the sign count are printed.** The audit's
  compact arm was "12.9 % better" on 50 held-out families in the mean, and worse than its control on the
  median family, with metalness improving on 9 of 50 and one material carrying 62 % of the metalness
  gain. Mean, median and "how many families improved" answer three different questions; print all three
  before quoting any of them, and name the items that carry a mean over a heavy tail. 8.32.
* **The checkpoint carries its frozen head.** A model that reads its frozen prior from `data/*.npz` at
  load time silently reinterprets every older checkpoint when that file is refitted. Store the head in
  the state dict and load it from there (`models.py:_load_stat_buffers`, `runs.py:build(cfg, state)`).
  8.31.
* **No hypothesis is at 0 % or 100 %.** Every one of them remains updatable: a clean 0.00e+00 on one check
  is a reason to look elsewhere next, not a proof, and "I verified this five times" is not a confidence
  level. Keep the list of live suspects and re-test the cheap ones when a new symptom appears. 8.27.
* **A read past the end of a device tensor can return 0 instead of raising.** The GPU library this study
  trains on does not bounds-check a gather (`MACHINE.md` records the observed behaviour), so reading a
  stale table is silent. Assert every auxiliary array's length against the pool at load, in every trainer:
  a shape mismatch is an error, a zero-filled read is a wrong number that trains for 50 minutes. 8.27.
* **A generalising prior and a memorising one are different claims.** Test with leave-materials-out
  and quote both numbers. 8.10, 8.15.

## 3. Attribution

* **One change per run.** Runs here are minutes; batching costs the conclusion. 8.12.
* **Hold the recipe fixed** when comparing architectures; a loss or lr change is itself a variable.
* **Intra-run comparisons say what happened in a run; they never say whether its deliverable is good.**
  Trajectories, a gate excursion, best-versus-final, where the curve peaked: all legitimate, all needed
  for diagnosis, stability and checkpoint choice, and none of them evidence of validity in either
  direction. Two checkpoints of one run are one deliverable at two points, not two deliverables.
  **Deliverable validity is decided only by comparing deliverables** - a constant, the previous ship, a
  competing configuration - under one harness, on material none of them saw, with the median and the
  sign count beside the mean. 8.33.
* **Run the control through the identical harness** and check it reproduces before interpreting
  anything else. 8.11.
* **Interactions are real**: neutral or negative alone can be positive together. 8.12.

## 4. Tooling and measurement hygiene

* **Never edit text files with a shell command** (`Set-Content`, `-replace` pipelines, `sed -i`): it mangles
  Unicode. Use the file edit/write tools. If a script must patch files, make it Python with an explicit
  `encoding="utf-8"` and keep this repository's text ASCII.
* **Assert the shape and the layout you think you have.** Both have been wrong: a "2K" benchmark that
  was 1K, a cached statistics table read as (mean, std, MAD) per channel when it is three groups of
  three channels, and `coarse_map(...)[0]` read as metalness when channel 0 is roughness. Recompute two
  or three rows from the source arrays before using a cached column, index channels by name, and assert
  `shape[0]` before believing a number. A near-unity correlation between two of your columns is
  bookkeeping, not discovery. Section 9.
* **Prove the harness on a tiny input before spending minutes on it.** A --selftest pass over ~3 items
  with printed assertions (right channel, right statistics source, right orientation, values in range)
  costs seconds; four full passes built on a wrong channel index cost half an hour and produced two
  retracted conclusions. Section 8.18.
* **Every long run writes its whole output to a log file, and you read the log afterwards.** Do not
  stream-read a live pass and do not re-run it to see a line you missed. Section 8.18.
* **Never run two jobs at once.** Timings inflate and comparisons break; start one, wait, then the
  next.
* **A test pass is tens of megapixels; a long run is for shippability.** A first pass on any new
  configuration - new architecture, new input, new augmentation - is 33 M px (1017 steps at
  32 768 px/step): does it train, is it stable, what do the maps look like. A long run
  (240 M px, or the shipped 960 M px) answers only "can this produce a shippable model" and is launched
  deliberately, one seed at a time, after the test pass is green - never as a first pass, never as a pair
  on spec. If a test pass diverges, the next step is a smaller test pass or a diagnosis, not a longer run.
  Wall-clock for each budget is in `MACHINE.md`. 8.28.
* **Never pipe a live training command into a consumer that closes early** (`Select-Object -First N` and
  friends): it kills the run. Redirect to a log and read the log.
* **Never `Start-Sleep`.** Use the background-job mechanism with `wait: true`.
* **When comparing an external contribution, diff the whole tree against every commit.** Hashing
  only the files that differ cannot find the base commit - they are the ones that were edited. Hash all
  tracked paths as blobs and compare against each commit's tree; the base is the commit the untouched
  files match, and the change is then one-directional instead of a merge. 8.32.
* **One fresh process per memory measurement**: peak working set is monotonic within a process, and
  `tracemalloc` reports nothing useful for torch tensors.
* **Name the checkpoint, and know if a number is a best or a final.** Best-of-monitor is optimistically
  biased and only comparable across runs that peaked at the same point; a best at half the run is
  evidence of plateau, not of quality. Check trend, final, and where the best fell.
* **Say which equivalence you have**: bit-identical, numerically equivalent, or metric-equivalent.
  Bit-identical means `torch.equal` on the real pipeline, both boundary modes, odd and degenerate
  sizes - and float expressions that differ in association are not identical.
* **Progress output, always.** A silent evaluator reads as hung; print every N items and evaluate only
  where the metric looks.

## 4a. The reference network description is the authority - read it, and do not insult it

* **`baseline_model_description.md` in the repository root is the reference network description.** Read the
  relevant section before reasoning about what the reference does, especially before calling something "part
  of the reference recipe". Section 5 is the training recipe, including the 50 % AO-baked-albedo substitution
  (stated purpose: robustness to inputs that already contain baked shading) and the 50 % Gaussian-blurred 9x9
  patch, which this repo's shipped recipe disables with `blur_p = 0.0`.
* **The metallicity hint is one of the model's most important features** (section 6): it is a
  **human-controlled input**, one of the network's inputs whose value the human sets so that when the network
  guesses wrong about metallicity the human can correct it. 0.5 is the neutral bulk default; 0/1 is an
  operator asserting a material. It is deliberately
  overridden to 0.5 with p = 0.5 during training **so the model is default-0.5-tolerant**, which is what the
  bulk path requires. It is a feature to be exercised and measured, never a defect, and it is never to be
  removed: the manual override is a reason the tool exists. REPORT 8.17 measured that training the hint
  policy improved bulk accuracy at hint 0.5 - the test of a feature doing real work.
* **Three things that must never be confused with one another.**
  * The `_XX_metalhint` image in `copyrighted_nocommit/` is the **evaluator's answer key**: it states what the
    output *should be* for that texture and exists to be scored against. It is **not an input**, and no file
    in that folder is ever an input to a run - not training, not a prior, not a calibration, not a constant.
  * The **metallicity hint** is a **human-controlled input** to the network (previous bullet).
  * The **metallicity gate** is a **mask**: the thing that decides when metallicity is allowed and when it is
    not, from the whole-image statistics. **"Mask" is reserved for the gate** - not for a metalness map, not
    for the hint, not for anything else.
* **Do not reconstruct the reference from measurements and call it knowledge.** A measurement can say what a
  number is; only the description says why it is there.

## 4b. What is a sample, and what is a set

* **The dataset is the directory.** `inputs/` is one flat directory of files named `<base>_<role>.<ext>`
  and the base is the set. Never persist a list of sets: a stored catalogue is a second source of truth
  that can disagree with the files silently, and one did - three materials whose metalness map was
  spelled with a different capital letter trained for months as fully dielectric while their maps sat
  unreferenced. `build_cache.py` enumerates the directory, reports every defect (a name that does not
  fit, a file attached to nothing, a duplicate role, a missing albedo or roughness, a size mismatch, a
  file that will not decode, two names differing only by case) and refuses to write when one exists.
  Read a filename for `<base>` and `<role>` and nothing else - not for quality, not for content. 9.

* **Two different kinds of thing live in the pool, and they are not interchangeable.**
  * `baked.npy` is **per-sample bookkeeping**: which of two albedo variants (plain, or albedo x AO) a row was
    built from, chosen by an independent coin flip per sample, used only to attach the matching whole-image
    fingerprint. It is never an input. No set is or is not baked - "the set's baked variant" is a category
    error, and one already produced a wrong analysis in this repository.
  * The metallicity `hint` is **sometimes a property of the set**: `D.metal_hint` derives it from that set's
    own metalness map (1.0 above 10 % mean metal, 0.0 below 2 %, linear between), so for the 106 sets with
    a map it is a property of the material. The 299 sets with no metalness map get 0.0 only because the
    map is zeros - a missing-file convention, not a property. Per sample, in both cases, the hint is
    flushed to 0.5 with p = 0.5 like dropout. "The set has no hint" is wrong; "this sample was given
    0.5" is right; "this set's hint is 0.0 because it has no metalness map" is right.
  Both are documented in `REPORT.md` section 1.

## 5. Language and specification

* **Name things for what they are.** A wrong noun produces wrong reasoning downstream. 8.11.
* **"Faster" is a claim about the same output.** 8.11.
* **Do not promote an unmeasured estimate in the spec to a requirement.** Report measurements and
  list levers with prices. 4, 8.11.
* **A simplification is not an improvement** without an ablation. 8.13.
* **Ask who measured a number before optimising against it.**

## 6. Writing it down

* **Findings go in `REPORT.md`**: what was built, what the numbers said, why. Rules go here.
* Negative results get the same care as positive ones.
* When a conclusion changes, correct the section; do not append a contradiction.
* Keep the report ASCII-only, and assert the section count after any anchor-based edit - repeated
  string replacement has already concatenated duplicate headings once.

## 7. Tooling

* **Use `uv` for every Python environment and package install** - `uv venv`, and
  `uv pip install --python <env>\Scripts\python.exe` - **never `python -m venv` and never `pip`.**
  `MACHINE.md` records why the alternatives fail on this workstation; the preference itself is not
  machine-specific and does not change between machines.
* **This workstation's paths, GPU backend, cache location and shell constraints live in `MACHINE.md`**, not
  here: read it before the first command in a session, and keep it current when the hardware or toolchain
  changes. Anything that is a property of this machine rather than a rule about the work belongs there.
* **Numbers measured on this machine belong in `REPORT.md`**, with the run that produced them. Throughput,
  batch ceilings and memory figures are results, not environment notes.

## 8. Pre-flight

1. Have I looked at the output at 1:1, in this session?
2. Is this number from the harness the report uses, from the right checkpoint, best or final?
3. Did the control reproduce in the same harness?
4. Was anything else running?
5. Per-channel, per-set, or just the aggregate?
6. Does the loss see what the metric sees?
7. `d out/d logit` at the model's own outputs, and the dead fraction?
8. More than one change in this run - can I attribute it?
9. Bit-identical, close, or metric-equivalent - and is that verified?
10. Does the claim survive being said out loud without the word "mean"?
