"""What does the metalness supervision actually look like, by provenance?

For every set: mean albedo luminance, the metalness fraction, and the correlation between them across
pixels. Then the same split by provenance group, because the catalogue is two datasets:

  ambientcg  241 sets, flat tiling scans, 30 with a measured metalness map
  hand_*     143 sets, a photograph of an object with a hand-drawn metalness mask (silhouette or region)

The question this answers: does the training data itself say "bright, detailed, object-shaped = metal"?
If it does, the appearance prior measured in 8.24 is learned from the labels, not from the material library.
"""
import json
import re
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sets = json.loads((ROOT / "data" / "sets.json").read_text())
CACHE = ROOT / "data"


def group(e):
    n = e["set"]
    if re.search(r"#[0-9]+K$", n):
        return "ambientcg"
    return "hand"


rows = []
for e in sets:
    z = np.load(CACHE / e["cache"])
    alb = z["albedo"].astype(np.float32) / 255.0
    met = z["metalness"].astype(np.float32) / 255.0
    lum = (0.2126 * alb[..., 0] + 0.7152 * alb[..., 1] + 0.0722 * alb[..., 2]).reshape(-1)
    m = met.reshape(-1)
    frac = float((m > 0.5).mean())
    rows.append(dict(set=e["set"], group=group(e), has_map=bool(e["has_metalness"]),
                     lum=float(lum.mean()), mfrac=frac, mmean=float(m.mean()),
                     corr=float(np.corrcoef(lum, m)[0, 1]) if m.std() > 1e-6 and lum.std() > 1e-6 else np.nan))

print(f"{'group':10s} {'sets':>5s} {'with map':>8s} {'any metal':>9s} {'mean mfrac':>10s} "
      f"{'mean corr(lum,metal)':>20s}")
for g in ("ambientcg", "hand"):
    G = [r for r in rows if r["group"] == g]
    hm = [r for r in G if r["has_map"]]
    am = [r for r in G if r["mfrac"] > 0.01]
    cs = [r["corr"] for r in am if not np.isnan(r["corr"])]
    print(f"{g:10s} {len(G):5d} {len(hm):8d} {len(am):9d} {np.mean([r['mfrac'] for r in G]):10.4f} "
          f"{np.mean(cs):+20.3f}")

print("\nmetal-carrying sets only: is metal where the picture is bright?")
am = [r for r in rows if r["mfrac"] > 0.01]
for g in ("ambientcg", "hand"):
    G = [r for r in am if r["group"] == g]
    c = np.array([r["corr"] for r in G if not np.isnan(r["corr"])])
    print(f"  {g:10s} n={len(G):3d}  corr(luminance, metalness): mean {c.mean():+.3f}, "
          f"median {np.median(c):+.3f}, frac>0.5 {float((c > 0.5).mean()):+.2f}, frac<-0.1 "
          f"{float((c < -0.1).mean()):+.2f}")

print("\nmetal fraction vs image brightness, metal-carrying sets (a 'bright object = metal' rule would "
      "give a positive correlation):")
for g in ("ambientcg", "hand"):
    G = [r for r in am if r["group"] == g]
    x = np.array([r["lum"] for r in G])
    y = np.array([r["mfrac"] for r in G])
    print(f"  {g:10s} corr(mean luminance, metal fraction) = {np.corrcoef(x, y)[0, 1]:+.3f} over {len(G)} sets")

print("\nthe 12 sets with the strongest luminance-metalness coupling:")
for r in sorted(am, key=lambda r: -(r["corr"] if not np.isnan(r["corr"]) else -9))[:12]:
    print(f"  {r['set'][:26]:26s} {r['group']:9s} metal {r['mfrac']:.3f}  lum {r['lum']:.3f}  "
          f"corr {r['corr']:+.3f}")
print("\nthe 8 strongest anti-correlations:")
for r in sorted(am, key=lambda r: (r["corr"] if not np.isnan(r["corr"]) else 9))[:8]:
    print(f"  {r['set'][:26]:26s} {r['group']:9s} metal {r['mfrac']:.3f}  lum {r['lum']:.3f}  "
          f"corr {r['corr']:+.3f}")
(ROOT / "runs" / "data_prior.json").write_text(json.dumps(rows, indent=0))
print("\nwrote runs/data_prior.json")
