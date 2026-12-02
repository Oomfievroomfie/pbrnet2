"""The canary test, stated properly: in the black-void background the albedo carries no evidence for the
target level, so any agreement between the predicted background and the target background there is identity.

Prints, per model, the predicted and target background level of each image of the pair, and how the pair's
difference lines up with the target's.
"""
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "work"))
from canary import load as canary_load  # noqa: E402
from pbrnet import descriptor as D, infer as INF, runs as RUN  # noqa: E402

PAIR = ("AM_BP1", "AM_BP3")
torch.set_num_threads(4)
MODELS = [tuple(x.split("@") if "@" in x else (x, "best")) for x in sys.argv[1:]] or [
    ("th8_ship", "best"), ("th8_dc", "best")]

imgs, tgts, masks = {}, {}, {}
for n in PAIR:
    alb, target, bg, corners = canary_load(n)
    imgs[n] = torch.from_numpy(alb).permute(2, 0, 1).float().div_(255)
    tgts[n] = np.asarray(target).astype(np.float32)          # (2, H, W) = [roughness, AO]
    masks[n] = (bg, corners)
bg = masks[PAIR[0]][0] & masks[PAIR[1]][0]
H, W = bg.shape
flat = np.flatnonzero(bg)
rng = np.random.default_rng(0)
flat = rng.choice(flat, min(len(flat), 4096), replace=False)
ys, xs = np.divmod(flat, W)
ys_t, xs_t = torch.from_numpy(ys), torch.from_numpy(xs)
tg = {n: tgts[n][:, ys, xs].mean(1) for n in PAIR}
print(f"background pixels {len(flat)}; albedo there is black in both images")
print(f"target background   BP1 {tg[PAIR[0]][0]:.4f} {tg[PAIR[0]][1]:.4f}   "
      f"BP3 {tg[PAIR[1]][0]:.4f} {tg[PAIR[1]][1]:.4f}   (roughness, AO)")

desc = {}
for n in PAIR:
    pyr = D.build_pyramid(D.extend_img(imgs[n][None], "circular"), "circular")
    d = D.sample_exact(pyr, ys_t, xs_t, H, W, "circular", torch.full((len(ys),), 0.5))
    desc[n] = torch.cat([d, D.colour_feats(d)], 1)

print(f"\n{'model':34s} {'pred background BP1':>22s} {'BP3':>12s} {'pred gap':>14s} {'target gap':>14s}  sign")
for tag, which in MODELS:
    model, _ = RUN.load_run(tag, which)
    model.eval()
    with torch.no_grad():
        vals = {}
        for n in PAIR:
            th = INF.image_summary(model, imgs[n], "circular")
            x = torch.cat([desc[n], th.expand(len(ys), -1)], 1)
            vals[n] = model.predict(x)[:, :2].mean(0).numpy()
    gp = vals[PAIR[0]] - vals[PAIR[1]]
    gt = tg[PAIR[0]] - tg[PAIR[1]]
    agree = "same" if (gp[0] * gt[0] > 0) and (gp[1] * gt[1] > 0) else "opposite"
    print(f"{tag + '@' + which:34s} {vals[PAIR[0]][0]:10.3f} {vals[PAIR[0]][1]:10.3f} "
          f"{vals[PAIR[1]][0]:5.3f} {vals[PAIR[1]][1]:6.3f} "
          f"{gp[0]:+7.3f} {gp[1]:+6.3f} {gt[0]:+7.3f} {gt[1]:+6.3f}  {agree}")
