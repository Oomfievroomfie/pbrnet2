"""Join the external coverage measurements with the catalogue's provenance and label structure.

No new inference: reads runs/coverage_external.json (per external image: predicted level, distances, nearest
library materials) and runs/data_prior.json (per set: provenance, metal fraction, luminance coupling), and
asks the questions that only make sense once the catalogue is known to be two datasets.
"""
import json
import re
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
cov = json.loads((ROOT / "runs" / "coverage_external.json").read_text())
prior = json.loads((ROOT / "runs" / "data_prior.json").read_text())
P = {r["set"]: r for r in prior}


def group(name):
    return P[name]["group"] if name in P else "?"


for tag, rows in cov.items():
    print(f"\n=== {tag}")
    nm = [r for r in rows if r["folder"] == "test_nometal"]
    ym = [r for r in rows if r["folder"] == "test_yesmetal"]
    for label, rs in (("no-metal folder", nm), ("real-metal folder", ym)):
        lv = np.array([r["mean05"] for r in rs])
        gf = np.array([group(r["near_f"]) == "hand" for r in rs])
        gt = np.array([group(r["near_t"]) == "hand" for r in rs])
        mf = np.array([P[r["near_t"]]["mfrac"] if r["near_t"] in P else 0.0 for r in rs])
        print(f"  {label}: {len(rs)} images, level {lv.mean():.3f}")
        print(f"    nearest by fingerprint is hand-assembled: {gf.mean() * 100:.0f}%   "
              f"by appearance: {gt.mean() * 100:.0f}%")
        print(f"    corr(level, nearest neighbour's metal fraction) = {np.corrcoef(lv, mf)[0, 1]:+.3f}")
        if gt.any() and (~gt).any():
            print(f"    level where nearest is hand-assembled {lv[gt].mean():.3f} vs ambientCG "
                  f"{lv[~gt].mean():.3f}")
    # how much of the catalogue is 'the bright object is the metal thing'
    hand_metal = [P[r["near_t"]] for r in rows if r["near_t"] in P and group(r["near_t"]) == "hand"]
    hm = [p for p in hand_metal if p["mfrac"] > 0.01]
    print(f"  nearest hand-assembled neighbours picked: {len(hand_metal)}, of which metal-carrying "
          f"{len(hm)} ({100 * len(hm) / max(1, len(hand_metal)):.0f}%)")

print("\ncatalogue composition, for reference:")
amb = [r for r in prior if r["group"] == "ambientcg"]
hand = [r for r in prior if r["group"] == "hand"]
for g, G in (("ambientcg", amb), ("hand-assembled", hand)):
    am = [r for r in G if r["mfrac"] > 0.01]
    print(f"  {g:15s} {len(G):3d} sets, {len(am):3d} carry any metal ({100 * len(am) / len(G):.0f}%), "
          f"mean metal fraction {np.mean([r['mfrac'] for r in G]):.3f}")
tot = [r for r in prior if r["mfrac"] > 0.01]
print(f"  metal-carrying sets: {len(tot)}; hand-assembled share "
      f"{100 * sum(1 for r in tot if r['group'] == 'hand') / len(tot):.0f}%")
cs = np.array([r["corr"] for r in tot if not np.isnan(r["corr"])])
print(f"  corr(albedo luminance, metalness) over metal-carrying sets: median {np.median(cs):+.2f}, "
      f"share above +0.5: {100 * float((cs > 0.5).mean()):.0f}%")
