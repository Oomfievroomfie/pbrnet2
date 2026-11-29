"""Train the 32x32 -> 9 statistics submodel offline, to convergence, letting it memorise.

384 materials, 9 targets each: this is a lookup table with a conv front end, so it should reach
essentially zero training error. That is the point - it becomes a per-material prior on the output
distribution, far stronger than anything trainable inside the converter's shared gradient budget.

Also runs a leave-materials-out cross-validation of the same architecture, which measures how much of
the prior survives on materials it has not seen. That is a property of the submodel, not a holdout of
the converter.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from pbrnet import data as DT
from pbrnet.stathead import StatHead, thumb32

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "data"


def load_all():
    sets = DT.load_sets()
    thumbs = np.stack([DT.load_thumbs(e)[0] for e in sets])
    stats = np.load(DATA_STATS)
    names = [e["set"] for e in sets]
    return names, thumbs, stats


DATA_STATS = ROOT / "data" / "out_stats.npy"


def fit(x, y, steps=6000, bs=128, lr=3e-3, hid=12, seed=0):
    torch.manual_seed(seed)
    m = StatHead(hid=hid)
    opt = torch.optim.Adam(m.parameters(), lr=lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps, eta_min=lr * 0.02)
    n = len(x)
    g = torch.Generator().manual_seed(seed)
    for i in range(steps):
        idx = torch.randint(0, n, (bs,), generator=g)
        pred = m(x[idx])
        loss = F.mse_loss(pred, y[idx])
        opt.zero_grad()
        loss.backward()
        opt.step()
        sched.step()
        if (i + 1) % 1000 == 0:
            with torch.no_grad():
                full = F.mse_loss(m(x), y).item()
            print(f"    step {i+1:5d}  batch {loss.item():.6f}  full-set MSE {full:.6f}", flush=True)
    with torch.no_grad():
        full = F.mse_loss(m(x), y).item()
    return m, full


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=6000)
    ap.add_argument("--hid", type=int, default=12)
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--out", default=str(OUT / "stathead.pt"))
    a = ap.parse_args()

    names, thumbs, stats = load_all()
    x = thumb32(thumbs)
    y = torch.from_numpy(stats)
    print(f"{len(names)} materials, x {tuple(x.shape)}, y {tuple(y.shape)}")
    print(f"target scale: mean |y| {y.abs().mean():.4f}, per-component std {y.std(0).mean():.4f}")

    print("== full fit (this is the one that gets frozen and taped on)")
    model, train_mse = fit(x, y, steps=a.steps, hid=a.hid)
    torch.save({"state_dict": model.state_dict(), "hid": a.hid, "train_mse": train_mse}, a.out)
    print(f"  saved {a.out}   full-set MSE {train_mse:.6f}")

    print("== leave-materials-out, same architecture (measures the prior on unseen materials)")
    g = np.random.default_rng(0)
    perm = g.permutation(len(names))
    folds = np.array_split(perm, a.folds)
    cvs = []
    for k, te in enumerate(folds):
        tr = np.concatenate([f for j, f in enumerate(folds) if j != k])
        msse = 0.0
        for comp in range(3):  # per output channel, so a constant predictor is a fair reference
            pass
        m, _ = fit(x[tr], y[tr], steps=a.steps // 2, hid=a.hid, seed=k)
        with torch.no_grad():
            pred = m(x[te])
        mse = F.mse_loss(pred, y[te]).item()
        # reference: predict the training-fold mean
        base = ((y[te] - y[tr].mean(0)) ** 2).mean().item()
        cvs.append((mse, base))
        print(f"  fold {k}: held-out MSE {mse:.6f}   constant-fold-mean MSE {base:.6f}  ratio {mse/base:.3f}")
    mse = float(np.mean([c[0] for c in cvs]))
    base = float(np.mean([c[1] for c in cvs]))
    print(f"  mean over folds: held-out {mse:.6f}  constant {base:.6f}  ratio {mse/base:.3f}")
    (OUT / "stathead_cv.json").write_text(json.dumps({"folds": cvs, "mean_mse": mse, "mean_base": base}, indent=1))


if __name__ == "__main__":
    main()
