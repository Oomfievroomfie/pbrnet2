# AGENTS.md - working notes for this repository

Written after a long session on `pbrnet4` in which most of the wasted time came from the same handful
of mistakes, repeated. Every item below is here because it actually happened and cost a run, a
conclusion, or the user's patience. Read this before measuring anything.

---

## 1. The one rule that keeps getting broken: look, then measure

* **Look at the output image before reasoning about it, and again before defending a conclusion.**
  In this project a full-resolution crop was repeatedly decisive where a number was not: a model
  ranked best by MSE was producing a dark, mottled two-tone map where the truth was a broad bright
  mass, and the "worse" model was producing a proper gradient. The metric said the opposite of the
  picture.
* **Never describe an image from memory.** Two descriptions given from memory were both wrong (one
  called a blobby rusted-metal ground truth a "thin outline"; another claimed a model "invented more
  false metal" when its predicted mean was lower and closer to the truth). Re-open the file, then
  describe.
* **Never judge an output by its own statistics.** "Predicted mean 0.26 vs truth 0.39" is not
  evidence of anything; a model can be badly wrong with a perfect mean and vice versa. A per-pixel
  difference *between two images* is fine and useful. A statistic *of one image* is not a verdict.
  "Bright means metal" reasoning was spurious in this dataset (corr(luma, metal) = -0.116).
* **Contact sheets get downscaled and lie.** A 3584-px strip is shown at ~2000 px, so 1-2 px
  structure is invisible. For fine detail render a small 1:1 crop, nearest-upscaled.
* **A sign-coded difference pane beats eyeballing brightness.** Render `pred - truth` on a fixed
  scale: darker = under, brighter = over. This is what finally located the failure in a
  false-metal case that grey-level impressions had mis-explained.

## 2. ML fundamentals that keep getting forgotten

* **A saturating activation at the bounds is a dead pixel.** For `sigmoid`, `d out/d logit = p(1-p)`.
  At `p = 1e-4` that is 1e-4: the pixel's error cannot move the network. A **binarised output
  histogram is therefore a failure state, not confidence** - especially when the target is a constant
  it happens to match. A model whose outputs span a gradient is still trainable; one pinned at the
  rails is not. Measure this directly: report `d out/d logit` at the model's own outputs and the
  fraction of pixels below a threshold.
  * measured here: plain sigmoid left 67 % of metalness pixels dead (76.5 % of the pixels that make
    up the false-metal population); a hard-clamped linear head left 81 % dead; `1.2*sigmoid(x)-0.1`
    left 0 % dead because exact 0 and 1 are reachable at `|x| ~ 2.4` where the derivative is 0.077.
* **If 0 and 1 are common, required targets, use a head that reaches them with gradient.**
  `1.2*sigmoid(x) - 0.1` (range -0.1..1.1, exact 0/1 at `x = -+ln 11`) is the cheapest correct
  parameterisation. Forcing a plain sigmoid to oversaturate to `|x| ~ 17`, or hard-clamping a linear
  head so everything outside [0,1] has zero gradient, are both wrong for different reasons.
* **The loss must see what the metric sees.** Clamping at inference only (metric clamps, loss does
  not) teaches the model to hedge away from 1, because an overshoot is penalised in the loss and
  forgiven by the metric.
* **Changing the input distribution at inference is a distribution shift, not a cheaper input.**
  Feeding a model interpolated or blended inputs it never trained on degrades it for that reason
  before any capacity argument applies (blended-input variant: roughness MAE 0.144 -> 0.171).
* **A checkpoint MSE cannot distinguish "confident" from "stuck".** Selection by held-out error is
  still right, but it must be read alongside the saturation/gradient state and the pictures.
* **Interpolating a vector field is not free when the vector is the raw sample field.** The 672 input
  numbers here are raw pyramid samples, so "thin the input vector" is "operate on a downsampled
  image". Only thinning the *set of predicted pixels* is different, and that is an output-resolution
  decision, not an optimisation.
* **Rank changes by what they change.** A per-pixel model can express a smooth function of local
  samples; it cannot express "this whole material is metal" without a global feature or gate. Match
  the mechanism to the failure, not the other way round.
* **Recompute cost before redesigning the algorithm.** Profiling first would have avoided a round of
  work: the descriptor was 48 % and the network 61 % of inference, so the "cheap descriptor" idea
  could never win more than ~1.3x.

## 3. Attribution: one change per run

* Three architecture changes were bundled into one run and reported as if each had earned its place.
  Ablated afterwards, one of them (bottleneck 16 -> 64) was **worse by 5 % on its own** and only
  paid off in combination; another helped alone but hurt once the first was present. Runs are 4-8
  minutes here - batching bought nothing and cost the entire conclusion.
* If you did batch, ablate before writing anything.
* When comparing, hold the recipe fixed. A loss or learning-rate change is itself a variable; a
  candidate that differs in loss AND architecture cannot be attributed.
* Run a **control through the identical harness**. Evaluating stride 1 through the same code path
  reproduced the recorded numbers exactly, which is what made the other rows trustworthy. When a
  control fails to reproduce, the harness or the checkpoint is wrong - stop and find out which.
* Interaction effects are real and common: two changes that are individually neutral or negative can
  be jointly positive. Do not conclude "keep/drop each part by its own delta".

## 4. Measurement hygiene (these cost actual runs)

* **Never run two jobs at once.** A "2048x2048" inference timing read 40.6 s against 29.2 s on an
  idle machine, and smaller deltas were wrong the same way. Start jobs one at a time; wait for the
  previous to finish.
* **Never `... | Select-Object -First N` on a live training command.** Closing the pipe kills the
  process mid-run (it happened twice, once from a filter and once from a truncating `Select-Object`).
  Redirect to a log file and read that.
* **Never `Start-Sleep`.** Use the job/`job_output` mechanism with `wait: true`.
* **Assert the shape you think you have, and the layout too.** `reps = size // src` evaluated to 1, so
  a row labelled 2048x2048 timed a 1024 image; the giveaway was identical wall clocks for both sizes.
  Assert `big.shape[:2] == (S, S)`. The same applies to cached tables: `data/out_stats.npy` is
  `[rough, ao, metal]` x `[means, stds, mads]` (groups of three channels), not (mean, std, MAD) per
  channel. A prior was fitted to column 6 for a week-of-work believing it was metalness prevalence;
  column 6 is roughness MAD. Before using any cached column, recompute two or three rows from the
  source arrays and compare. The tell was corr(col 6, col 3) = 0.992 - two statistics of the same
  channel - and "too good a correlation" is nearly always a bookkeeping error, not a discovery.
* **One fresh process per memory measurement.** `psutil` peak working set is a high-water mark for
  the whole process, so earlier calls pollute later readings. `tracemalloc` reports 0 MB for torch
  tensors - useless here; use the OS working set.
* **Name the checkpoint.** A baseline control was run on `r4_baseline` (0.02448) when the report's
  reference row is `r7_baseline` (0.02157). Also, stale entries can sit in a shared results file from
  an older generation of runs. Check which run a number came from.
* **Bit-identical means `torch.equal`, on the real pipeline, both modes, odd and degenerate sizes.**
  Float expressions differing only in association are not identical: `(a+b)/2` vs `a+(b-a)/2` differ
  by one ulp (5.96e-08), and blending rows-then-columns vs columns-then-rows differs too. Match the
  reference's arithmetic and order if you claim "identical".
* **Know whether a number is a best or a final, and never compare them across models.** `best.pt` is
  the max of ~25 noisy monitor reads, so it is optimistically biased and the bias grows with the
  number of reads. Two runs are only comparable on this axis if both peaked at the same point of
  their trajectories. A best that lands at 50 % of the run while the other lands at 95 % is not a
  ranking - it is evidence that the first has plateaued (or is oscillating) and the second is still
  improving. Check the trajectory: trend, final value, and where the best occurred. Before quoting
  any best-vs-best comparison, confirm the two bests are at comparable progress.
* **A verified claim that the control reproduces is worth more than a plausible delta.** The stride-1
  control landed on the recorded numbers exactly; that is what made the rest of the table usable.
  When a control fails to reproduce, stop and find out why before interpreting anything else.
* **Say which kind of result you have:** bit-identical, numerically equivalent, or merely
  metric-equivalent. Do not let "unchanged" cover all three.
* **Slow + silent looks hung.** An evaluator printed once per 384-set pass and looked dead for nine
  minutes. Print progress every N items, and evaluate only where the metric looks (sample points, not
  full-image maps).

## 5. Language and specification discipline

* **Name things for what they are.** The 672 input numbers are raw colour samples in a neighbourhood,
  not a compressed "feature field"; calling them one produced a whole section of reasoning that was
  wrong, plus a claimed baseline variant that should never have been measured. If the noun is wrong,
  everything built on it is.
* **"Faster" is a claim about the same output.** Doing less work and producing a lower-resolution
  result is a different product, not an optimisation, and must never be compared against a
  full-resolution reference.
* **Do not turn an unmeasured estimate into a requirement.** "Low hundreds of MB at 2K" came from the
  spec's author, who never measured it. Report the measurement (1.83 GB peak at 2K, 0.28 GB of which
  is the interpreter) and list levers with prices; do not claim a violation of a number nobody stood
  behind.
* **A simplification is not an improvement.** Removing a redundant head can be justified as
  simplification; do not dress it as a gain without an ablation. "Clamping a sigmoid" was presented as
  an improvement when it is a no-op by construction.
* **Ask who measured a number before optimising against it.**

## 6. Reporting and honesty

* Negative results get the same care as positive ones, with the numbers that killed them.
* State the failure mode and the mechanism, not just the delta.
* When a conclusion changes, correct the section rather than appending a contradiction. When a metric
  ranking contradicts the pictures, say so and find out which is wrong.
* Keep a failure log with: what was built, what the numbers said, why it happened. It is the most
  re-read part of the report.
* Keep the report ASCII-only and free of anchor-duplication damage: three copies of a heading were
  concatenated by repeated string replacements. Assert the section count after editing.

## 7. Environment specifics for this box

* Windows AMD desktop; PyTorch **CPU only**. Do not attempt torch-directml (abandoned, broken).
* Use `C:\Program Files\Git\cmd\git.exe`; msys git fails with `CreateFileMapping ... Win32 error 5`.
* PowerShell: no `&&`, no heredocs (`<<`), no multi-line inline Python via quotes. Write patch
  scripts to files and run them.
* `runs.ps1 "<tag>" "<tag> --flags;tag2 --flags"` trains sequentially in one process chain and writes
  `runs/<prefix>.txt`. Always let it finish; it is the only way timings stay honest.

## 8. Pre-flight checklist before claiming anything

1. Have I looked at the output image at 1:1, in this session, not from memory?
2. Is this number from the harness the report uses, dated from the right checkpoint?
3. Did I run the control in the same harness, and did it reproduce?
4. Was anything else running on the machine?
5. Have I read per-channel and per-set, not just the aggregate?
6. Is the loss seeing what the metric sees?
7. What is `d out/d logit` at the model's own outputs, and what fraction is dead?
8. If I changed more than one thing, can I attribute the result?
9. Is this bit-identical, close, or just metric-equivalent - and can I say which with evidence?
10. Does the claim survive being said out loud without the word "mean" in it?
