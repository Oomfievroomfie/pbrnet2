"""What is actually in the 54-number summary, and what did that do to every measurement built on it?

`work/build_stats.py` stores, per set: for 9 pyramid levels, the per-channel mean and standard deviation.
Box averaging preserves the global mean and every level is re-upsampled to full resolution, so all nine
level-means are the same three numbers repeated nine times. That has two consequences beyond waste:

  1. The effective input is ~30 distinct numbers, with brightness (3 values) repeated nine times.
  2. Any distance measured in per-feature z units - the "inter-material distance", the residuals, the
     canary pair's separation - weights brightness nine times as heavily as any single standard deviation,
     because 27 of the 54 coordinates are the same three values.

This prints the duplicate structure, the effective rank, and the brightness share of the z metric.
"""
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "work"))
from pbrnet import data as DT  # noqa: E402


def main():
    g = np.load(ROOT / "data" / "gstats.npy")
    n, d = g.shape
    s = g.reshape(n, 9, 2, 3)
    print(f"gstats {g.shape}: {n} sets x 54 = 9 levels x (mean rgb, std rgb)")

    means = s[:, :, 0, :]                     # (n, 9, 3)
    spread = means.max(1) - means.min(1)      # (n, 3) disagreement between the nine level-means
    print(f"\n  the nine level-means, per set: max disagreement across levels "
          f"{spread.max():.3e}, mean {spread.mean():.3e}")
    print(f"  -> the 27 'mean' columns are {3} numbers repeated 9 times, exactly ({spread.max() == 0.0})")

    uniq = g[:, :3]
    print(f"  distinct columns: 3 means + 27 stds = 30; duplicated: 24 of 54 are copies")

    # how much does the summary vary, and where
    sd = g.std(0)
    print(f"\n  per-column std over the {n} sets:")
    print(f"    mean columns   {np.round(sd[:3], 4)}   (level 0 means)")
    print(f"    mean copies    {np.round(sd[6:12], 4)}   (level 1,2 - same numbers)")
    print(f"    std columns    min {sd[3:].min():.4f}  max {sd[3:].max():.4f}")

    # effective rank of the table, in z units, and the share carried by brightness
    z = (g - g.mean(0)) / np.maximum(g.std(0), 1e-9)
    sv = np.linalg.svd(z - z.mean(0), compute_uv=False)
    ev = sv ** 2 / (sv ** 2).sum()
    print(f"\n  effective rank: {int((ev > 0.01).sum())} components above 1 % of variance")
    print(f"    first three: " + ", ".join(f"{v * 100:.1f} %" for v in ev[:3]))

    # the z-metric's weighting: what fraction of the total feature variance is in the duplicated
    # brightness columns?
    mean_cols = np.array([(i % 6) < 3 for i in range(54)])
    v = z.var(0)
    share = v[mean_cols].sum() / v.sum()
    pair = np.sqrt(((z[:, None, :] - z[None, :, :]) ** 2).mean(-1))
    np.fill_diagonal(pair, np.inf)
    near = pair.min(1).mean()
    print(f"\n  share of the summary's total (z-normalised) variance in the 27 mean columns, which hold")
    print(f"  3 distinct numbers: {share * 100:.1f} %;  the 27 std columns: {(1 - share) * 100:.1f} %")
    print(f"  mean nearest-neighbour distance in this metric: {near:.3f} z")
    print("\n  So the gate's 'whole-image statistics' are mostly one brightness triple, and any z-unit")
    print("  number in the report silently weights brightness nine times per std feature.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
