"""How much identity does a 4x4 thumbnail carry about the canary pair, versus an 8x8 one?

The canary result at 30 M px is that the 4x4 arm reproduces the pair's crossing much less than the 8x8 arm -
but it also fits the whole catalogue worse, so "memorises less" and "learned less" are confounded. This
measures the representation side of the question directly, with no network involved: how far apart are the two
images of the pair in each thumbnail space, relative to the spread of the catalogue in that space?

If the 4x4 pair distance is small compared with the catalogue spread, a 4x4 summary carries less identity
about the pair, and weaker memorisation is the expected consequence rather than an independent finding.

Usage: python work/pair_distance.py
"""
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "work"))
from pbrnet import data as DT  # noqa: E402

PAIR = ("AM_BP1", "AM_BP3")


def main():
    sets = DT.load_sets()
    names = [e["set"] for e in sets]
    ia, ib = names.index(PAIR[0]), names.index(PAIR[1])
    print(f"{len(sets)} sets; pair indices {ia}, {ib}")
    for size in (4, 8):
        tab = np.load(ROOT / "data" / f"thumb{size}.npy").astype(np.float32)
        X = tab[:, 0, 0].reshape(len(tab), -1)                  # scale 1, plain: what the model is given
        pair_d = float(np.abs(X[ia] - X[ib]).mean())
        # catalogue spread: mean pairwise distance over 200 sets, and the nearest-neighbour distance
        idx = np.random.default_rng(0).choice(len(X), 200, replace=False)
        sub = X[idx]
        d = np.abs(sub[:, None, :] - sub[None, :, :]).mean(-1)
        np.fill_diagonal(d, np.inf)
        nn = float(np.median(d.min(1)))
        # rank of the pair distance among all catalogue pairs
        allsd = np.abs(X[:, None, :] - X[None, :, :]).mean(-1)
        rank = int((allsd[ia] < allsd[ia, ib]).sum())
        print(f"\n  {size}x{size} thumbnail ({X.shape[1]} values)")
        print(f"    pair distance |BP1 - BP3|           {pair_d:.4f}")
        print(f"    median nearest-neighbour distance   {nn:.4f}")
        print(f"    pair distance / median NN           {pair_d / nn:.2f}x")
        print(f"    BP1's nearest neighbour is BP3?     {int(np.argmin(allsd[ia])) == ib} "
              f"(rank of BP3 among BP1's {len(X) - 1} distances: {rank})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
