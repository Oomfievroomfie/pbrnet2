"""Per-material holdout error by provenance, joined positionally to the point order the evaluator uses.

runs/interpret.json stores per-material arrays in the order `EV.points_for('hold')` emits them, which is
`DT.load_sets()` order; runs/data_prior.json is keyed by set name. Nothing is recomputed.
"""
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
import sys  # noqa: E402
sys.path.insert(0, str(ROOT / "work"))
from pbrnet import data as DT  # noqa: E402

names = [e["set"] for e in DT.load_sets()]
prior = {r["set"]: r for r in json.loads((ROOT / "runs" / "data_prior.json").read_text())}
interp = json.loads((ROOT / "runs" / "interpret.json").read_text())
assert len(names) == 384

for tag, D in interp.items():
    mse = np.array(D["mse"])            # (384, 3)
    metal = np.array(D["metal"])
    grp = np.array([prior[n]["group"] for n in names])
    mfrac = np.array([prior[n]["mfrac"] for n in names])
    lum = np.array([prior[n]["lum"] for n in names])
    corr = np.array([prior[n]["corr"] if not np.isnan(prior[n]["corr"]) else 0.0 for n in names])
    print(f"\n=== {tag}")
    print(f"  {'group':14s} {'sets':>5s} {'r':>8s} {'ao':>8s} {'m':>8s}")
    for g in ("ambientcg", "hand"):
        k = grp == g
        print(f"  {g:14s} {int(k.sum()):5d} {mse[k, 0].mean():8.5f} {mse[k, 1].mean():8.5f} "
              f"{mse[k, 2].mean():8.5f}")
    am = mfrac > 0.01
    print(f"  {'metal-carrying':14s} {int(am.sum()):5d} {mse[am, 0].mean():8.5f} "
          f"{mse[am, 1].mean():8.5f} {mse[am, 2].mean():8.5f}")
    print(f"  {'no metal':14s} {int((~am).sum()):5d} {mse[~am, 0].mean():8.5f} "
          f"{mse[~am, 1].mean():8.5f} {mse[~am, 2].mean():8.5f}")
    print(f"  corr(metalness MSE, set metal fraction) = {np.corrcoef(mse[:, 2], mfrac)[0, 1]:+.3f}")
    print(f"  corr(metalness MSE, luminance)          = {np.corrcoef(mse[:, 2], lum)[0, 1]:+.3f}")
    print(f"  corr(metalness MSE, label's own brightness coupling) = "
          f"{np.corrcoef(mse[:, 2], corr)[0, 1]:+.3f}")
