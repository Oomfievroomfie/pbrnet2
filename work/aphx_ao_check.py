"""One-off: do the 20 added APHX sets have an AO map at all, and is the baked variant a no-op there?

Context: `data/baseline_pool/baked.npy` was stale after the catalogue merge (672 000 flags for a
707 000-row pool), and the device trainer's gather returns 0 past the end of a tensor, so every row of
the added sets got baked = 0. Whether that mattered depends on whether those sets have an AO map.
"""
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "work"))
from pbrnet import data as DT  # noqa: E402

sets = DT.load_sets()
aphx = [e for e in sets if e["set"].startswith("APHX_")]
print(f"{len(aphx)} APHX sets in the catalogue")
for e in aphx:
    alb, rough, ao, metal = DT.load_arrays(e)
    a = alb.astype(np.float32)
    same = float(np.abs(a - a * (ao.astype(np.float32) / 255.0)[..., None]).max())
    print(f"  {e['set']:22s} shape {alb.shape[1]}x{alb.shape[0]}  ao min {ao.min():3d} max {ao.max():3d} "
          f"unique {len(np.unique(ao)):4d}  max|alb - alb*ao| {same:.3f}")

n_flat = 0
for e in sets:
    ao = DT.load_arrays(e)[2]
    if ao.min() == 255 and ao.max() == 255:
        n_flat += 1
print(f"sets whose AO is 255 everywhere (baked variant is a no-op): {n_flat} of {len(sets)}")
baked = np.load(ROOT / "data" / "baseline_pool" / "baked.npy")
setidx = np.load(ROOT / "data" / "baseline_pool" / "set.npy")
names = [e["set"] for e in sets]
rows = {n: int((setidx == i).sum()) for i, n in enumerate(names) if n.startswith("APHX_")}
print(f"pool rows belonging to APHX sets: {sum(rows.values())} of {len(baked)} "
      f"({100 * sum(rows.values()) / len(baked):.1f} %)")
print(f"baked flag set on those rows: {int(baked[setidx >= len(names) - len(aphx)].sum())}")
