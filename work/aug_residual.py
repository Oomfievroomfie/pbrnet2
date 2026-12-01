"""How wrong is the summary for a sample that got a gamma?

The summary (54 whole-image statistics) is built from a stored table row, transformed by the augmentation.
Tint, gain, hue and saturation are linear colour maps, so the transform is exact in the means (A m) and in
the variances (sum_j A_ij^2 var_j). Gamma is a power: there is no way to apply it to a stored mean, so a
sample that receives a gamma carries the summary of the *un-gamma'd* image. Same for the clips.

That is a pairing defect inside a single sample, not a bias in the augmentation distribution: the pixels
say one thing and the summary beside them says another, and at inference the two always agree.

Measured in the training cloud's own z units (per-feature standardisation over the 404 sets), with the
median nearest-neighbour distance between two *different* materials for scale.

Usage: python work/aug_residual.py
"""
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "work"))
from build_stats import stats_from_image  # noqa: E402
from pbrnet import data as DT  # noqa: E402

N = 24
LUMA = np.array([0.299, 0.587, 0.114], np.float32)
EYE = np.eye(3, dtype=np.float32)


def hue_matrix(deg):
    c, s = np.cos(np.deg2rad(deg)), np.sin(np.deg2rad(deg))
    J = np.full((3, 3), 1.0 / 3.0, np.float32)
    K = np.array([[0.0, 1.0, -1.0], [-1.0, 0.0, 1.0], [1.0, -1.0, 0.0]], np.float32) / np.sqrt(3.0)
    return c * EYE + (1.0 - c) * J + s * K


def sat_matrix(s):
    return s * EYE + (1.0 - s) * LUMA[None, :]


def apply_color(a01, tint=(1, 1, 1), gain=1.0, hue_deg=0.0, sat=1.0, gamma=1.0, clip=True):
    A = sat_matrix(sat) @ hue_matrix(hue_deg) @ np.diag(np.asarray(tint, np.float32) * gain)
    a = a01 @ A.T                              # per-pixel 3-vector times A^T
    if clip:
        a = np.clip(a, 0.0, 1.0)
    if gamma != 1.0:
        a = a ** gamma
        if clip:
            a = np.clip(a, 0.0, 1.0)
    return a, A


def summary_paths(table54, A, gamma):
    """(what the trainer passes today, what the image actually has after the linear part only)."""
    s = table54.reshape(9, 2, 3).astype(np.float32)
    mean = np.einsum("ij,lj->li", A, s[:, 0, :])
    var = np.einsum("ij,lj->li", A * A, s[:, 1, :] ** 2)
    linear = np.stack([mean, np.sqrt(np.maximum(var, 1e-8))], 1).reshape(-1)
    return linear, linear          # both are the linear-only summary; gamma is never applied to either


def main():
    g = np.load(ROOT / "data" / "gstats.npy")
    mu, sd = g.mean(0), np.maximum(g.std(0), 1e-6)
    z = (g - mu) / sd
    d = np.sqrt(((z[:, None, :] - z[None, :, :]) ** 2).mean(-1))
    np.fill_diagonal(d, np.inf)
    nn = float(np.median(d.min(1)))
    print(f"inter-material distance in z units: median nearest neighbour {nn:.2f}")

    sets = DT.load_sets()[:N]
    gstats = np.load(ROOT / "data" / "gstats.npy")
    names = [e["set"] for e in DT.load_sets()]
    cases = [
        ("tint 1.2/0.8/1.2", dict(tint=(1.2, 0.8, 1.2))),
        ("hue +25 deg", dict(hue_deg=25.0)),
        ("saturation 0.4", dict(sat=0.4)),
        ("saturation 1.6", dict(sat=1.6)),
        ("gain 1.5", dict(gain=1.5)),
        ("gamma 0.4", dict(gamma=0.4)),
        ("gamma 1.8", dict(gamma=1.8)),
        ("gamma 2.5", dict(gamma=2.5)),
        ("gain 1.5 + gamma 1.8", dict(gain=1.5, gamma=1.8)),
        ("gamma 1.8 + tint 1.2", dict(gamma=1.8, tint=(1.2, 0.8, 1.2))),
    ]
    rows = {name: [] for name, _ in cases}
    rows_clip = {name: [] for name, _ in cases}
    for e in sets:
        alb, *_ = DT.load_arrays(e)
        a01 = alb.astype(np.float32) / 255.0
        row54 = gstats[names.index(e["set"])]
        for name, kw in cases:
            for clip, store in ((True, rows_clip), (False, rows)):
                aug, A = apply_color(a01, clip=clip, **kw)
                truth = stats_from_image(
                    torch.from_numpy(np.ascontiguousarray(aug)).permute(2, 0, 1)[None]).numpy()
                passed, _ = summary_paths(row54, A, kw.get("gamma", 1.0))
                store[name].append(float(np.sqrt((((truth - passed) / sd) ** 2).mean())))
    print(f"\n  {'case':24s} {'residual, no clip':>18s} {'residual, clipped':>18s}"
          f"   (inter-material {nn:.2f})")
    for name, _ in cases:
        a = float(np.median(rows[name]))
        b = float(np.median(rows_clip[name]))
        mark = lambda v: "exact" if v < 0.02 else ("** big **" if v > nn else "small")
        print(f"  {name:24s} {a:13.2f} {mark(a):10s} {b:13.2f} {mark(b)}")
    print("\n  'no clip' isolates the algebra (A m and sum_j A_ij^2 var_j on the stored table); 'clipped'")
    print("  is the real pipeline, where every op saturates at 1 and the summary has no counterpart for")
    print("  that. Gamma is never applied to the summary at all in either column.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
