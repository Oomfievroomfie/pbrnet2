"""Probe runs/c404_fam960 (REPORT.md 8.33): where does the reopened canary crossing live, and is the
held-out roughness loss a level error or a shape error?

P1  the nine numbers the deployment head gives BP1 vs BP3, and the same from the out-of-fold head
    that never saw the `am_bp` family (the training-time feature)
P2  the crossing with the prior held constant, with each image's own prior, with the BP1 prior on both,
    and with pixels swapped but priors kept - the four interventions that identify the route
P3  per-material mean error on the held-out test families: bias (level) vs spread (shape)
"""
import json
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "work"))
from canary import load as canary_load  # noqa: E402
from pbrnet import data as DT, descriptor as D, infer as INF, models as M, runs as RUN  # noqa: E402
from pbrnet.material_split import families, split_materials  # noqa: E402

PAIR = ("AM_BP1", "AM_BP3")
POINTS = 4096
torch.set_num_threads(4)


def prior_np(th, head):
    with torch.no_grad():
        return M.thumbnail_prior(th, *head).numpy()


def nine(model, th):
    return model.head9(th).detach().numpy()


# ------------------------------------------------------------------ P1: the two heads on the pair
head_npz = np.load(ROOT / "data" / "stathead_grouped8_reg_cv.npz")
fit_sets = [str(s) for s in head_npz["fit_sets"]]
fold_ids = np.asarray(head_npz["fold_ids"])
sets = DT.load_sets()
groups = families(sets)
fold_of = {n: int(f) for n, f in zip(fit_sets, fold_ids)}
canary_fold = fold_of[PAIR[0]]
print(f"the canary family is {groups[PAIR[0]]!r}, prior fold {canary_fold}; fits include it: "
      f"{PAIR[0] in fit_sets}")
oof = [torch.from_numpy(np.asarray(head_npz[f"fold{canary_fold}_{k}"], np.float32))
       for k in M.STAT_BUFFER_NAMES]

names = ["rough_m", "ao_m", "metal_m", "rough_s", "ao_s", "metal_s", "rough_mad", "ao_mad", "metal_mad"]
thumbs, imgs = {}, {}
for n in PAIR:
    alb, target, bg, corners = canary_load(n)
    imgs[n] = torch.from_numpy(alb).permute(2, 0, 1).float().div_(255)
    thumbs[n] = INF._thumb(imgs[n], 8)

dep = {n: nine(RUN.load_run("c404_fam960", "best")[0], thumbs[n])[0] for n in PAIR}
oofp = {n: prior_np(thumbs[n], oof)[0] for n in PAIR}
print("\nP1  nine numbers, BP1 - BP3, deployment head vs the out-of-fold head")
for i, nm in enumerate(names):
    print(f"    {nm:10s} deployment {dep[PAIR[0]][i] - dep[PAIR[1]][i]:+.4f}"
          f"   out-of-fold {oofp[PAIR[0]][i] - oofp[PAIR[1]][i]:+.4f}")

# ------------------------------------------------------------------ P2: the four interventions
model = RUN.load_run("c404_fam960", "best")[0]
model.eval()
targets, own_pred, fixed_pred, const_pred, pixswap = [], [], [], [], []
common_bg = None
tgts = {}
for n in PAIR:
    alb, target, bg, corners = canary_load(n)
    tgts[n] = np.asarray(target).astype(np.float32)   # (2, H, W) = [roughness, AO]
    common_bg = bg if common_bg is None else (common_bg & bg)
flat = np.flatnonzero(common_bg)
flat = np.random.default_rng(0).choice(flat, min(len(flat), POINTS), replace=False)
H, W = common_bg.shape
ys, xs = np.divmod(flat, W)
ys_t, xs_t = torch.from_numpy(ys), torch.from_numpy(xs)

desc, lbl = {}, {}
for n in PAIR:
    pyr = D.build_pyramid(D.extend_img(imgs[n][None], "circular"), "circular")
    d = D.sample_exact(pyr, ys_t, xs_t, H, W, "circular", torch.full((len(ys),), 0.5))
    desc[n] = torch.cat([d, D.colour_feats(d)], 1)
    lbl[n] = tgts[n][:, ys, xs]

with torch.no_grad():
    for n in PAIR:
        other = PAIR[1] if n == PAIR[0] else PAIR[0]
        own = model.head9(thumbs[n])
        x = torch.cat([desc[n], thumbs[n].expand(len(ys), -1)], 1)
        own_pred.append(model.predict(x)[:, :2].mean(0).numpy())
        # lbl[n] is (2, N) = [roughness, AO] at the sampled pixels; the gap is per channel
        targets.append(np.asarray(lbl[n]).mean(1))
        xo = torch.cat([desc[n], thumbs[other].expand(len(ys), -1)], 1)
        fixed_pred.append(model.predict(xo)[:, :2].mean(0).numpy())
        xc = torch.cat([desc[n], thumbs[n].expand(len(ys), -1)], 1)
        const_pred.append(model(xc, prior=torch.zeros(len(ys), 9)).clamp(0, 1)[:, :2].mean(0).numpy())
        xp = torch.cat([desc[other], thumbs[n].expand(len(ys), -1)], 1)
        pixswap.append(model.predict(xp)[:, :2].mean(0).numpy())
tg = targets[0] - targets[1]
print(f"\nP2  BP1 - BP3 background gap over {len(flat)} aligned pixels (roughness, AO)")
print(f"    target                     {tg[0]:+.4f} {tg[1]:+.4f}")
for label, vals in (("own summary", own_pred), ("summary exchanged", fixed_pred),
                    ("nine numbers zeroed", const_pred), ("pixels exchanged", pixswap)):
    g = vals[0] - vals[1]
    print(f"    {label:22s}     {g[0]:+.4f} {g[1]:+.4f}")

# ------------------------------------------------------------------ P3: level vs shape on test families
sets_all = DT.load_sets()
fam = split_materials(sets_all, groups, 0)
test = fam["test"]
sizes = {e["set"]: e for e in sets_all}
bias, spread = [], []
with torch.no_grad():
    for entry in test:
        alb, *maps = DT.load_arrays(entry)
        h, w = alb.shape[:2]
        rng = np.random.default_rng(0)
        flat2 = rng.choice(h * w, min(2048, h * w), replace=False)
        yy, xx = np.divmod(flat2, w)
        img = torch.from_numpy(alb).permute(2, 0, 1).float().div_(255)
        pyr = D.build_pyramid(D.extend_img(img[None], "circular"), "circular")
        d = D.sample_exact(pyr, torch.from_numpy(yy), torch.from_numpy(xx), h, w, "circular",
                           torch.full((len(flat2),), 0.5))
        th = INF._thumb(img, 8).expand(len(flat2), -1)
        x = torch.cat([d, D.colour_feats(d), th], 1)
        pred = model.predict(x)
        y = torch.from_numpy(np.stack([m[yy, xx] for m in maps], axis=1)).float().div_(255)
        for ch in range(3):
            bias.append(float(pred[:, ch].mean() - y[:, ch].mean()))
            spread.append(float(pred[:, ch].std() - y[:, ch].std()))
bias = np.array(bias).reshape(-1, 3)
spread = np.array(spread).reshape(-1, 3)
var_total = (bias ** 2 + spread ** 2)
print(f"\nP3  held-out test materials ({len(test)}): prediction minus target, per material")
for ch, nm in enumerate(("roughness", "AO", "metalness")):
    print(f"    {nm:10s} mean bias {bias[:, ch].mean():+.4f} (|bias| {np.abs(bias[:, ch]).mean():.4f})"
          f"  std change {spread[:, ch].mean():+.4f} (|.| {np.abs(spread[:, ch]).mean():.4f})"
          f"  share of squared error from bias {np.mean(bias[:, ch] ** 2) / np.mean(var_total[:, ch]):.0%}")
