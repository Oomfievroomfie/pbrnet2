"""Is the 54-number summary better than a 4x4 box-filtered micro-thumbnail?

The summary is rank 5 with half its variance in a brightness triple (`work/summary_anatomy.py`): it is
mostly "how bright and how contrasty is this image". A 4x4 box-filtered thumbnail is 48 numbers that keep
where the brightness is, so it should carry strictly more about the material.

Test: predict each of the nine per-material output statistics (`data/out_stats.npy`: means, stds and MADs
of roughness / AO / metalness) from each representation, with 5-fold cross-validation over the 404 sets,
and report the error as a fraction of the target's own standard deviation. Lower is better; 1.0 means "no
better than predicting the mean".

Also reported: the effective rank of each representation, and the same test for predicting "this material
contains metal" (the gate's own target).

Usage: python work/thumb_vs_summary.py [--thumb N]   (N = thumbnail size, default 4)
"""
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "work"))
from pbrnet import data as DT  # noqa: E402


def ridge_cv(X, Y, folds=5, lam=1.0, seed=0):
    """K-fold ridge; returns per-target MAE divided by the target's own sd."""
    n = len(X)
    rng = np.random.default_rng(seed)
    idx = rng.permutation(n)
    err = np.zeros(Y.shape[1])
    sd = np.maximum(Y.std(0), 1e-9)
    for f in range(folds):
        te = idx[f::folds]
        tr = np.setdiff1d(idx, te)
        mu, s = X[tr].mean(0), np.maximum(X[tr].std(0), 1e-9)
        Xt = (X[tr] - mu) / s
        Xv = (X[te] - mu) / s
        ym = Y[tr].mean(0)
        W = np.linalg.solve(Xt.T @ Xt + lam * np.eye(X.shape[1]), Xt.T @ (Y[tr] - ym))
        pred = Xv @ W + ym
        err += np.abs(pred - Y[te]).mean(0) / sd
    return err / folds


def rank(X):
    z = (X - X.mean(0)) / np.maximum(X.std(0), 1e-9)
    sv = np.linalg.svd(z - z.mean(0), compute_uv=False)
    ev = sv ** 2 / (sv ** 2).sum()
    return int((ev > 0.01).sum()), ev[:3]


def thumbs(size):
    sets = DT.load_sets()
    out = []
    for e in sets:
        alb, *_ = DT.load_arrays(e)
        a = alb.astype(np.float32) / 255.0
        h, w = a.shape[:2]
        ys = np.linspace(0, h, size + 1).astype(int)
        xs = np.linspace(0, w, size + 1).astype(int)
        t = np.empty((size, size, 3), np.float32)
        for i in range(size):
            for j in range(size):
                block = a[ys[i]:ys[i + 1], xs[j]:xs[j + 1]]
                t[i, j] = block.mean((0, 1)) if block.size else 0.0
        out.append(t.reshape(-1))
    return np.stack(out)


def output_stats():
    """Per-set means, stds and MADs of the three output maps, for all 404 sets.

    `data/out_stats.npy` only covers the original 384 (and the 20 added sets were inserted alphabetically
    in the middle, so its row order no longer lines up with `gstats`), so recompute here from the cached
    maps rather than guess the alignment.
    """
    out = []
    for e in DT.load_sets():
        _, rough, ao, metal = DT.load_arrays(e)
        t = np.stack([rough, ao, metal], 0).astype(np.float32) / 255.0
        flat = t.reshape(3, -1)
        mean = flat.mean(1)
        std = flat.std(1)
        mad = np.abs(flat - mean[:, None]).mean(1)
        out.append(np.concatenate([mean, std, mad]))
    return np.stack(out)


def main():
    sizes = [4, 8, 16]
    if "--thumb" in sys.argv:
        sizes = [int(sys.argv[sys.argv.index("--thumb") + 1])]
    g = np.load(ROOT / "data" / "gstats.npy")
    n = len(g)
    Y = output_stats()
    print(f"{n} sets; targets 9 (rough/AO/metal x mean/std/MAD); CV MAE / target sd, lower is better")
    assert Y.shape[0] == n, (Y.shape, n)

    variants = [("summary (54)", g)]
    for size in sizes:
        variants.append((f"thumb {size}x{size} ({size * size * 3})", thumbs(size)))
    for size in sizes:
        variants.append((f"summary + thumb {size}", np.concatenate([g, thumbs(size)], 1)))

    ym = (Y[:, 2] > 0.01).astype(np.float32)[:, None]
    print(f"\n  {'representation':24s} {'rank':>4s}  {'nine statistics (mean CV err)':>28s}"
          f"  {'contains metal':>14s}")
    for name, X in variants:
        r, _ = rank(X)
        e = ridge_cv(X, Y).mean()
        g_e = ridge_cv(X, ym)[0]
        print(f"  {name:24s} {r:4d}  {e:28.3f}  {g_e:14.3f}")
    print(f"\n  ('contains metal' target: {ym.mean() * 100:.0f} % of sets carry metal; "
          f"sd {ym.std():.3f}, so predicting the majority class scores {min(ym.mean(), 1 - ym.mean()):.3f})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
