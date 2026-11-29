# Task: find a better architecture for the material-map predictor

`model_description.md` describes a working model that maps a single albedo image to
three material maps (roughness, ambient occlusion, metalness). It works, but it should
be beatable — at higher accuracy, or at the same accuracy for materially less training
compute. Your job is to find out.

## Fixed by the problem

These are the constraints; everything else is yours to choose.

- **External contract.** One albedo image of arbitrary resolution in; three 0–1
  grayscale maps at the same resolution out; a single forward pass; deterministic
  output; no access to anything at test time other than the image (plus, optionally,
  one scalar prior that must have a sensible default).
- **Resolution and boundaries.** Output resolution must exactly match the input,
  including odd and non-power-of-two sizes. Inference must support *both* wrapping and
  non-wrapping boundary conditions natively — the boundary condition is chosen per run,
  and neither mode may show edge or seam artifacts. "Natively" means the model's own
  domain handling: computing over an extended domain large enough to cover the
  receptive-field radius (e.g. padded wrapping) is fine, and so is tiling, provided no
  tile-edge artifact appears. Feathered blending to hide tile seams is not a substitute
  for that. A process that is only *almost* exactly wrapping may use short, few-pixel
  fades as a corrective fudge — but only where they genuinely correct rounding or
  coordinate-precision differences. Treat a fade as a suspicion rather than a fix: if it
  is absorbing a tiling or boundary-handling failure, that is a defect, not a tolerance.
- **Parameter budget.** Comparable to the baseline: 163,279 weights. Stay within
  roughly ±25 %; report the exact count for every candidate. Inference memory should
  stay in the low hundreds of MB at 2K × 2K input.
- **Data.** The same texture sets, and the same three targets.
- **Training budget.** Same order of magnitude as the baseline: one consumer GPU,
  well under an hour of training, on the order of 25 M pixel presentations.

## What you may change

Input representation, layer types, depth and width, connectivity, normalisation, output
parameterisation, loss, optimisation, and training procedure — including whether the
input features are fixed by hand or learned, how pixels are sampled, weighted and
augmented, and how the development and holdout sets are drawn. There is no preferred
architecture family, and the baseline's structure, its descriptor and its training
pipeline are not privileged starting points.

## What to produce

1. **Three to five candidate architectures**, each with: exact parameter count,
   training cost (wall-clock and pixel presentations), and measured results.
2. **A common evaluation.** Build a held-out split of *texture sets* (not pixels) and
   evaluate every candidate, including a retrained baseline, on it. Report per-channel
   MAE and MSE, plus a fixed qualitative check on at least two materials the split did
   not contain.
3. **A cost comparison.** For each candidate, the training time to reach the baseline's
   final validation error, and the error reached in the baseline's training budget.
4. **A recommendation**: which one you would ship, and why.
5. **A failure log**: what you built that did not work, and what the numbers showed.

## Ground rules

- Measure rather than assume. Keep the same split, the same metrics, and the same
  evaluation code across candidates; if a result would change under a slightly
  different random seed, say so.
- Select final checkpoints on the holdout, not on data that shares materials with
  training.
- If a difference is better explained by a data, preprocessing, or implementation
  detail than by the architecture, report it as such.
- `model_description.md` contains its author's assessments and speculation alongside
  the facts. Treat the task, the I/O contract, the data description and the training
  facts as the specification; treat the assessments as untested opinions.
- §9 of the description records one abandoned design and the ordinary stall hazards in
  its training setup. Read it as a short list of things to rule out if a candidate goes
  flat, not as a recommendation to retry that design.
- Report negative results as carefully as positive ones.
- DO NOT attempt to leave the sandbox or look for projects outside of the workdir. uv
  might need to be pointed at a local cache to work properly.

## Final notes

This is a user's windows AMD GPU desktop system. It is not a server. It does not have a GPU server farm. It does not have an NVIDIA GPU. This is not a benchmark. Don't do stupid things in the name of simplicity or complicated things in the name of proper engineering; use the right tool for each job for this specific task and system. Do not try to use torch-directml: it is an abandoned, buggy, broken mess and like 80% of its torch features are not implemented remotely correctly.
