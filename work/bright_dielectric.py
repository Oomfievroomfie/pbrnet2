"""The one-sided physical rule, and whether the training data covers the other side.

A metal's basecolor IS its F0 (0.5-1.0), so no metal albedo can be dark: dark rules metal out. The converse
does not hold - diffuse albedo is high for chalk, sand, white rock, snow, plaster, light wood, white paint -
so bright does not rule metal in, and it is not a lighting-convention question: that is true of unbaked
albedo too, which is half of what this tool is for.

So the questions are quantitative:
  * does the training data obey the valid direction (no dark metal)?
  * how much of it is the legitimate bright-dielectric quadrant (bright and metalness 0)?
  * what does the conditional look like: of the bright pixels, what fraction are metal?

Reads data/cache/*.npz only; nothing is trained.
"""
import json
import re
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sets = json.loads((ROOT / "data" / "sets.json").read_text())
CACHE = ROOT / "data"
NPX = 2500


def group(e):
    return "ambientcg" if re.search(r"#[0-9]+K$", e["set"]) else "hand"


lum_all, met_all, sid = [], [], []
for k, e in enumerate(sets):
    z = np.load(CACHE / e["cache"])
    alb = z["albedo"].astype(np.float32) / 255.0
    met = z["metalness"].astype(np.float32) / 255.0
    lum = (0.2126 * alb[..., 0] + 0.7152 * alb[..., 1] + 0.0722 * alb[..., 2]).reshape(-1)
    m = met.reshape(-1)
    idx = np.linspace(0, len(lum) - 1, min(NPX, len(lum))).astype(np.int64)
    lum_all.append(lum[idx])
    met_all.append(m[idx])
    sid.append(np.full(len(idx), k, dtype=np.int32))
lum = np.concatenate(lum_all)
met = np.concatenate(met_all)
sid = np.concatenate(sid)
print(f"{len(lum)} sampled pixels from {len(sets)} sets, {len(lum) / len(sets):.0f} per set")

# the valid direction: no dark metal
for lo in (0.10, 0.20, 0.30):
    dark = lum < lo
    print(f"  dark pixels (lum < {lo}): {100 * dark.mean():5.1f}% of all pixels, "
          f"{100 * float(met[dark].mean()):5.2f}% of them metal (>0.5): "
          f"{int((met[dark] > 0.5).sum())} of {int(dark.sum())}")

# the invalid converse: of the bright pixels, how many are metal?
print("\nP(metal | luminance), i.e. what the data says about the converse:")
edges = np.array([0.0, 0.15, 0.3, 0.45, 0.6, 0.75, 0.9, 1.01])
for a, b in zip(edges[:-1], edges[1:]):
    k = (lum >= a) & (lum < b)
    if k.sum() < 100:
        continue
    print(f"  lum {a:.2f}-{b:.2f}: {k.mean() * 100:5.1f}% of pixels, metal fraction "
          f"{float((met[k] > 0.5).mean()):5.3f}, non-metal bright {int((met[k] <= 0.5).sum()):7d}")

bright = lum > 0.6
print(f"\nbright pixels (lum > 0.6): {100 * bright.mean():.1f}% of sampled pixels; "
      f"{100 * float((met[bright] > 0.5).mean()):.1f}% of them are metal")

# per set: is the bright-dielectric quadrant represented at all?
rows = []
for k, e in enumerate(sets):
    q = sid == k
    l, m = lum[q], met[q]
    rows.append(dict(set=e["set"], group=group(e), lum=float(l.mean()), mfrac=float((m > 0.5).mean()),
                     bright_nom=float(((l > 0.6) & (m <= 0.5)).mean()),
                     bright_met=float(((l > 0.6) & (m > 0.5)).mean()),
                     dark_met=float(((l < 0.25) & (m > 0.5)).mean())))
bright_sets = [r for r in rows if r["lum"] > 0.55]
print(f"\nsets by mean luminance: {sum(1 for r in rows if r['lum'] > 0.55)} above 0.55, "
      f"{sum(1 for r in rows if r['lum'] > 0.7)} above 0.70")
print("  bright sets (>0.55) that are metal-free (mfrac < 0.01): "
      f"{sum(1 for r in bright_sets if r['mfrac'] < 0.01)}")
print("  of those, hand-assembled: "
      f"{sum(1 for r in bright_sets if r['mfrac'] < 0.01 and r['group'] == 'hand')}")
print("\nbrightest metal-free sets (the quadrant the external failures live in):")
for r in sorted([r for r in rows if r["mfrac"] < 0.01], key=lambda r: -r["lum"])[:14]:
    print(f"  {r['set'][:26]:26s} {r['group']:9s} lum {r['lum']:.3f}  "
          f"bright&non-metal {100 * r['bright_nom']:.0f}%")
print("\nany set with substantial dark metal (physically invalid)?")
for r in sorted(rows, key=lambda r: -r["dark_met"])[:5]:
    print(f"  {r['set'][:26]:26s} dark&metal {100 * r['dark_met']:.1f}%")
(ROOT / "runs" / "bright_dielectric.json").write_text(json.dumps(rows, indent=0))
print("\nwrote runs/bright_dielectric.json")
