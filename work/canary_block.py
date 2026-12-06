"""Canary background read for a full-image conv model (BlockUNet).

The pair has black-void backgrounds whose albedo carries no evidence for the target level there, so
agreement in that region is identity, not inference.  Prints the predicted and target background
levels of each image and renders both predictions for looking at.

    work\\.venv\\Scripts\\python.exe work\\canary_block.py block_tg25m
"""
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "work"))
from canary import load as canary_load  # noqa: E402
from pbrnet import infer as INF, runs as RUN  # noqa: E402

PAIR = ("AM_BP1", "AM_BP3")
OUT = ROOT / "runs" / "canary_block.png"


def to_img(a):
    return (np.clip(a, 0, 1) * 255 + 0.5).astype(np.uint8)


def main():
    tag = sys.argv[1] if len(sys.argv) > 1 else "block_tg25m"
    imgs, tgts, masks = {}, {}, {}
    for n in PAIR:
        alb, target, bg, corners = canary_load(n)
        imgs[n] = torch.from_numpy(alb).permute(2, 0, 1).float().div_(255)
        tgts[n] = np.asarray(target, dtype=np.float32)
        masks[n] = (bg, corners)
    bg = masks[PAIR[0]][0] & masks[PAIR[1]][0]
    flat = np.flatnonzero(bg)
    rng = np.random.default_rng(0)
    flat = rng.choice(flat, min(len(flat), 4096), replace=False)
    model, cfg = RUN.load_run(tag)
    model.eval()
    print(f"{tag} ({cfg['model']}, {cfg.get('n_params')} params)")
    print(f"target background (roughness, AO): "
          f"BP1 {tgts[PAIR[0]][:, bg].mean(1)[0]:.4f} {tgts[PAIR[0]][:, bg].mean(1)[1]:.4f}   "
          f"BP3 {tgts[PAIR[1]][:, bg].mean(1)[0]:.4f} {tgts[PAIR[1]][:, bg].mean(1)[1]:.4f}")
    preds = {}
    with torch.no_grad():
        for n in PAIR:
            preds[n] = INF.full_map(model, imgs[n], mode="circular", tile=0).numpy()
    for n in PAIR:
        r, a = preds[n][0][bg].mean(), preds[n][1][bg].mean()
        tr, ta = tgts[n][0][bg].mean(), tgts[n][1][bg].mean()
        print(f"  {n}: pred background r {r:.4f} a {a:.4f}   target r {tr:.4f} a {ta:.4f}")
    gp = np.array([preds[PAIR[0]][0][bg].mean() - preds[PAIR[1]][0][bg].mean(),
                   preds[PAIR[0]][1][bg].mean() - preds[PAIR[1]][1][bg].mean()])
    gt = np.array([tgts[PAIR[0]][0][bg].mean() - tgts[PAIR[1]][0][bg].mean(),
                   tgts[PAIR[0]][1][bg].mean() - tgts[PAIR[1]][1][bg].mean()])
    print(f"  gap predicted {gp[0]:+.4f} {gp[1]:+.4f}   target {gt[0]:+.4f} {gt[1]:+.4f}   "
          f"crossing reproduced: {np.sign(gp[0]) == np.sign(gt[0]) and np.sign(gp[1]) == np.sign(gt[1])}")

    # render albedo | target r | target a | prediction r | prediction a, stacked for the pair
    rows = []
    for n in PAIR:
        img = imgs[n].permute(1, 2, 0).numpy()
        panels = [to_img(img)]
        for ch in (0, 1):
            panels.append(to_img(np.repeat(tgts[n][ch][..., None], 3, -1)))
        for ch in (0, 1):
            panels.append(to_img(np.repeat(preds[n][ch][..., None], 3, -1)))
        rows.append(np.concatenate(panels, 1))
    sep = np.full((8, rows[0].shape[1], 3), 128, np.uint8)
    mont = np.concatenate([rows[0], sep, rows[1]], 0)
    Image.fromarray(mont).save(OUT)
    print("wrote", OUT)


if __name__ == "__main__":
    main()
