"""Do the auxiliary inputs get the same augmentations as the main descriptor? Measure the mismatch.

The model's inputs and where they come from:

  desc (672)       pool sample: 1x / 0.5x / 0.25x box downscale, then per-batch per-channel tint
                   (0.8-1.2), optional gain/gamma, optional AO-baked albedo, dihedral permutation
  chroma (27)      computed from the sampled desc                        -> inherits everything above
  local (48)       computed from the sampled desc                        -> inherits everything above
  hint (3 slots)   per-material scalar, 50 % dropout to 0.5              -> augmented
  stats (54)       ONE frozen native-resolution row per material         -> augmented by nothing
  head9 (9)        computed from those 54                                -> inherits the mismatch

The tint is a per-channel multiply and the gain is a global multiply, and a box pyramid is linear, so a
tinted image's octave means and stds are exactly the tint times the untinted ones. That means the
statistics *could* have been augmented in step with the descriptor at no cost, and were not.

This script measures how far a fingerprint moves under each augmentation, relative to the distance
between different materials - i.e. whether the training pair (augmented descriptor, frozen fingerprint)
looks like two different materials.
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


def stats_of(alb_u8, tint=(1.0, 1.0, 1.0), gain=1.0):
    a = alb_u8.astype(np.float32) / 255.0 * np.asarray(tint, dtype=np.float32) * gain
    x = torch.from_numpy(np.ascontiguousarray(a)).permute(2, 0, 1)[None]
    return stats_from_image(x).numpy()


def transform_analytic(s, tint, gain):
    """What the augmented fingerprint should be, from the untinted one - exact for a linear pyramid.

    Layout from build_stats.py is per level [mean r, mean g, mean b, std r, std g, std b], so the
    channel of feature j is j % 3 (not the interleaved [mean r, std r, ...] I first assumed).
    """
    assert s.shape[-1] == 54
    ch = np.arange(54) % 3
    t = np.asarray(tint, dtype=np.float32)[ch]
    return s * t * gain


def main():
    g = np.load(ROOT / "data" / "gstats.npy")
    mu, sd = g.mean(0), np.maximum(g.std(0), 1e-6)
    z = (g - mu) / sd
    # typical distance between two different materials
    d = np.sqrt(((z[:, None, :] - z[None, :, :]) ** 2).mean(-1))
    np.fill_diagonal(d, np.inf)
    nn = d.min(1)
    print(f"inter-material distance in z space: median nearest-neighbour {np.median(nn):.2f}, "
          f"median of all pairs {np.median(d[d < np.inf]):.2f}")

    sets = DT.load_sets()[:N]
    rows = []
    for i, e in enumerate(sets):
        alb, rough, ao, metal = DT.load_arrays(e)
        s0 = stats_of(alb)
        variants = {
            "tint 1.2/0.8/1.2": ((1.2, 0.8, 1.2), 1.0),
            "gain 1.5": ((1.0, 1.0, 1.0), 1.5),
            "gain 0.55": ((1.0, 1.0, 1.0), 0.55),
        }
        line = []
        for name, (tint, gain) in variants.items():
            exact = stats_of(alb, tint, gain)
            approx = transform_analytic(s0, tint, gain)
            err = float(np.abs(exact - approx).max())
            shift = float(np.sqrt((((exact - s0) / sd) ** 2).mean()))
            line.append((name, shift, err))
        # AO-baked albedo, which half of all samples are given
        baked = (alb.astype(np.float32) / 255.0 * (ao.astype(np.float32) / 255.0)[..., None])
        sb = stats_from_image(torch.from_numpy(np.ascontiguousarray(baked)).permute(2, 0, 1)[None]).numpy()
        shift_baked = float(np.sqrt((((sb - s0) / sd) ** 2).mean()))
        rows.append((e["set"], line, shift_baked))
        print(f"  {e['set'][:28]:28s} " + "  ".join(f"{n}: shift {s:.2f} (analytic err {err:.1e})"
                                                   for n, s, err in line)
              + f"  baked: shift {shift_baked:.2f}")

    shifts = {name: float(np.median([r[1][k][1] for r in rows]))
              for k, (name, _, _) in enumerate(rows[0][1])}
    errs = np.array([r[1][k][2] for r in rows for k in range(3)])
    baked_shift = float(np.median([r[2] for r in rows]))
    print(f"\nmedian fingerprint shift under each augmentation (z units):")
    for name, v in shifts.items():
        print(f"  {name:18s} {v:.2f}")
    print(f"  {'AO-baked albedo':18s} {baked_shift:.2f}")
    print(f"analytic transform error, max over all materials/both: {errs.max():.2e} "
          f"(so the tint/gain can be applied to the fingerprint exactly)")
    print(f"\nfor comparison, median nearest-neighbour distance between different materials: "
          f"{np.median(nn):.2f}")
    print("a shift near 1 or more means the sample's descriptor and its fingerprint were, to the gate,")
    print("two different materials")


if __name__ == "__main__":
    main()
