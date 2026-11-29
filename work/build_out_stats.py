"""Per-material output statistics: mean, std and mean absolute deviation of each target map.

Targets for the statistics head: for a material whose metalness is uniformly zero, all three numbers
are zero, so a head that predicts them conditions the per-pixel model on "this material has no metal
anywhere". Computed over the whole texture, matching the thumbnail the head sees at inference.
"""
import json
from pathlib import Path

import numpy as np

from pbrnet import data as DT

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "data" / "out_stats.npy"


def main():
    sets = DT.load_sets()
    rows = []
    for e in sets:
        _, rough, ao, metal = DT.load_arrays(e)
        m = np.stack([rough, ao, metal], -1).astype(np.float32) / 255.0
        mu = m.mean((0, 1))
        sd = m.std((0, 1))
        mad = np.abs(m - mu).mean((0, 1))
        rows.append(np.concatenate([mu, sd, mad]))
    arr = np.stack(rows).astype(np.float32)
    np.save(OUT, arr)
    print("wrote", OUT, arr.shape)
    print("mean over materials of (mu, sd, mad) per channel:")
    print(np.round(arr.mean(0).reshape(3, 3), 4))
    zero_metal = arr[:, 2] <= 1e-3
    print(f"materials with zero metalness: {int(zero_metal.sum())} / {len(arr)}")


if __name__ == "__main__":
    main()
