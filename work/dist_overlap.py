"""Do the augmented input distributions of AM_BP1 and AM_BP3 overlap?

The pair differs by a monotone contrast curve and nothing else (checked with my own eyes and numerically:
pixel-aligned, shift (0, 0), mean |diff| 0.046, `work/canary_look.py`). Augmentation is supposed to make
the two images produce *overlapping* input clouds, so that no function of the input can say which image a
sample came from and the model is forced to give one answer for both. If a classifier can still identify
the image from part of the input, the augmentation is not reaching that part - and that part is where the
memorisation the canary detects comes from.

So: sample the trainer's own augmentation (tint, gain, gamma, dihedral, position) for both images, then
ask a linear classifier to predict which image a sample came from, per input block:

    672 descriptor   the sampled colour field the trunk sees
    27  chroma       derived from the descriptor
    54  stats        the whole-image fingerprint, in two forms:
                       shipped - the set's table row, times tint and gain (never gamma)   <- what trains
                       exact   - stats_from_image of the augmented image                  <- what it should be
    9   head9        the frozen oracle's output, a function of the fingerprint

A block at ~50 % held-out accuracy is not leaking identity (its clouds overlap). ~100 % means that block
alone identifies the image. Splits: positions held out within the same draws, and draws held out
entirely (the honest test of whether the distributions overlap, not whether a specific draw can be
memorised).

Usage: python work/dist_overlap.py [--selftest]
"""
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "work"))
from build_stats import stats_from_image  # noqa: E402
from pbrnet import data as DT  # noqa: E402
from pbrnet import descriptor as D  # noqa: E402

PAIR = ("AM_BP1", "AM_BP3")
AUGS = 40          # augmentation draws per image
POS = 64           # positions per draw
CH = np.arange(54) % 3


def set_index():
    return {e["set"]: i for i, e in enumerate(DT.load_sets())}


def load_alb(name):
    sets = {e["set"]: e for e in DT.load_sets()}
    alb, *_ = DT.load_arrays(sets[name])
    return alb


def draw_aug(rng, tint_p=0.5, expo=True):
    """One photometric draw, the same distribution work/tg_train.py uses (clipped, as shipped)."""
    tint = np.ones(3, np.float32)
    if rng.random() < tint_p:
        tint = rng.uniform(0.8, 1.2, size=3).astype(np.float32)
    gain = float(rng.uniform(0.55, 1.5)) if (expo and rng.random() < 0.5) else 1.0
    gam = float(rng.uniform(0.7, 1.45)) if (expo and rng.random() < 0.5) else 1.0
    return tint, gain, gam


def apply_aug(a01, tint, gain, gam):
    a = np.clip(a01 * tint, 0, 1)
    a = np.clip(a * gain, 0, 1)
    return np.clip(a ** gam, 0, 1)


def build(rng, gstats, sidx):
    """-> per-block feature matrices and the image label of every row."""
    blocks = {k: [] for k in ("desc", "chroma", "stats_shipped", "stats_exact")}
    labels, draws = [], []
    for label, name in enumerate(PAIR):
        alb = load_alb(name)
        a01 = alb.astype(np.float32) / 255.0
        H, W = alb.shape[:2]
        table = gstats[sidx[name]].astype(np.float32)
        for j in range(AUGS):
            tint, gain, gam = draw_aug(rng)
            aug = apply_aug(a01, tint, gain, gam)
            img = torch.from_numpy(np.ascontiguousarray(aug)).permute(2, 0, 1)[None]
            pyr = D.build_pyramid(D.extend_img(img, "circular"), "circular")
            ys = rng.integers(0, H, size=POS)
            xs = rng.integers(0, W, size=POS)
            hh = torch.full((POS,), 0.5)
            d = D.sample_exact(pyr, torch.as_tensor(ys), torch.as_tensor(xs), H, W, "circular", hh)
            perm = PERMS[rng.integers(0, len(PERMS))]
            d = torch.cat([d[:, :3], d[:, 3:][:, perm]], 1)
            ch = D.colour_feats(d)
            shipped = np.clip(np.clip(table * tint[CH], 0, 1) * gain, 0, 1)
            exact = stats_from_image(img).numpy()      # [54]
            blocks["desc"].append(d[:, 3:].numpy())
            blocks["chroma"].append(ch.numpy())
            blocks["stats_shipped"].append(np.repeat(shipped[None], POS, 0))
            blocks["stats_exact"].append(np.repeat(exact[None], POS, 0))
            labels.append(np.full(POS, label))
            draws.append(np.full(POS, label * AUGS + j))
    out = {k: np.concatenate(v, 0) for k, v in blocks.items()}
    out["label"] = np.concatenate(labels)
    out["draw"] = np.concatenate(draws)
    return out


def lda_accuracy(X, y, train, test, lam=1e-2):
    """Ridge-regularised least-squares discriminant; returns held-out accuracy."""
    X = X - X[train].mean(0)
    s = X[train].std(0) + 1e-8
    X = X / s
    A = X[train]
    t = (y[train] * 2.0 - 1.0)
    w = np.linalg.solve(A.T @ A + lam * len(A) * np.eye(A.shape[1]), A.T @ t)
    pred = (X[test] @ w > 0).astype(int)
    return float((pred == y[test]).mean()), w


def normalised_stats(s54, how):
    """Photometrically normalised versions of the 54-number summary, for the overlap test.

    The point of a global summary is a property of the *material*, not of its contrast, so the question
    is which construction stops it identifying the image. Layout is 9 levels x (mean rgb, std rgb).

      ratio  - divide each level's mean and std by the level-0 mean of the same channel
      logbit - log-ratio of the same (keeps the small numbers usable through a linear classifier)
      shape  - ratio of each level's std to the level-0 std of the same channel, means dropped
    """
    s = s54.reshape(9, 2, 3)                     # [level, 0=mean/1=std, channel]
    base_mean = s[0, 0, :]                       # [channel]
    base_std = s[0, 1, :]
    eps = 1e-4
    if how == "ratio":
        out = s.copy()
        out[:, 0, :] = s[:, 0, :] / (base_mean[None, :] + eps)
        out[:, 1, :] = s[:, 1, :] / (base_mean[None, :] + eps)
        return out.reshape(-1)
    if how == "logbit":
        out = s.copy()
        out[:, 0, :] = np.log(s[:, 0, :] / (base_mean[None, :] + eps) + 1e-3)
        out[:, 1, :] = np.log(s[:, 1, :] / (base_mean[None, :] + eps) + 1e-3)
        return out.reshape(-1)
    if how == "shape":
        out = s[:, 1, :] / (base_std[None, :] + eps)
        return out.reshape(-1)
    raise ValueError(how)


def main():
    if "--selftest" in sys.argv:
        return selftest()
    rng = np.random.default_rng(0)
    gstats = np.load(ROOT / "data" / "gstats.npy")
    sidx = set_index()
    data = build(rng, gstats, sidx)
    n = len(data["label"])
    print(f"{n} samples: {len(PAIR)} images x {AUGS} draws x {POS} positions")
    print(f"  base rate would be {max(data['label'].mean(), 1 - data['label'].mean()):.2f}")

    blocks = {
        "descriptor (672)": data["desc"],
        "chroma (27)": data["chroma"],
        "stats, shipped (54)": data["stats_shipped"],
        "stats, exact (54)": data["stats_exact"],
        "stats, exact + ratio-normalised": np.stack([normalised_stats(r, "ratio")
                                                     for r in data["stats_exact"]]),
        "stats, exact + log-ratio": np.stack([normalised_stats(r, "logbit")
                                              for r in data["stats_exact"]]),
        "stats, exact + std-shape only": np.stack([normalised_stats(r, "shape")
                                                   for r in data["stats_exact"]]),
        "full, shipped stats": np.concatenate([data["desc"], data["chroma"], data["stats_shipped"]], 1),
        "full, exact stats": np.concatenate([data["desc"], data["chroma"], data["stats_exact"]], 1),
        "full, exact + log-ratio stats": np.concatenate(
            [data["desc"], data["chroma"],
             np.stack([normalised_stats(r, "logbit") for r in data["stats_exact"]])], 1),
    }
    # two splits: positions held out inside the same draws, and whole draws held out
    draws = np.unique(data["draw"])
    held = set(draws[::2].tolist())
    across_train = np.array([d not in held for d in data["draw"]])
    across_test = ~across_train
    idx = np.arange(n)
    rng2 = np.random.default_rng(1)
    perm_i = rng2.permutation(n)
    within_train = np.zeros(n, bool)
    within_train[perm_i[: n // 2]] = True
    within_test = ~within_train

    print(f"\n  {'block':22s} {'within draws':>13s} {'across draws':>13s}")
    for name, X in blocks.items():
        a, _ = lda_accuracy(X, data["label"], within_train, within_test)
        b, _ = lda_accuracy(X, data["label"], across_train, across_test)
        print(f"  {name:22s} {a * 100:12.1f}% {b * 100:12.1f}%")
    print("\n  50 % = the two images are indistinguishable to that block; 100 % = it identifies the image")
    return 0


def selftest():
    """Shapes, ranges, the permutation table, and that zero augmentation is a no-op."""
    global PERMS
    print(f"  dihedral permutations: {len(PERMS)}")
    assert len(PERMS) == 8, len(PERMS)
    for p in PERMS:
        assert len(p) == 669, len(p)
        assert sorted(np.asarray(p).tolist()) == list(range(669)), "not a permutation of the 669 slots"
    alb = load_alb(PAIR[0])
    a01 = alb.astype(np.float32) / 255.0
    aug = apply_aug(a01, np.ones(3, np.float32), 1.0, 1.0)
    assert np.abs(aug - a01).max() == 0.0, "zero augmentation must be a no-op"
    img = torch.from_numpy(np.ascontiguousarray(aug)).permute(2, 0, 1)[None]
    s = stats_from_image(img).numpy()
    gstats = np.load(ROOT / "data" / "gstats.npy")
    sidx = set_index()
    row = gstats[sidx[PAIR[0]]]
    err = float(np.abs(s - row).max())
    print(f"  stats_from_image vs the stored table row: max |diff| {err:.2e}")
    assert err < 1e-4, "the stored table is not stats_from_image of the unaugmented image"
    pyr = D.build_pyramid(D.extend_img(img, "circular"), "circular")
    d = D.sample_exact(pyr, torch.tensor([10]), torch.tensor([10]), *alb.shape[:2], "circular",
                       torch.tensor([0.5]))
    print(f"  descriptor row: {tuple(d.shape)}, range [{float(d.min()):.3f}, {float(d.max()):.3f}], "
          f"hint slots {d[0, :3].tolist()}")
    assert tuple(d.shape) == (1, 672) and float(d.min()) >= 0 and float(d.max()) <= 1
    ch = D.colour_feats(d)
    print(f"  chroma row: {tuple(ch.shape)}, range [{float(ch.min()):.3f}, {float(ch.max()):.3f}]")
    assert tuple(ch.shape) == (1, 27)
    print("  SELFTEST PASS")
    return 0


PERMS = [(np.asarray(p, dtype=np.int64)[:, None] * 3 + np.arange(3)[None, :]).reshape(-1)
         for _, p in D.permutations()]      # 669-slot index, as work/train.py builds it


if __name__ == "__main__":
    sys.exit(main())
