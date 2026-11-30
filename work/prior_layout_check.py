"""Establish the real layout of out_stats, then cross-validate the prior against each statistic.

Layout found: groups of three channels, not (mean, std, MAD) per channel.
  cols 0..2  = roughness, AO, metalness MEANS
  cols 3..5  = roughness, AO, metalness STDs
  cols 6..8  = roughness, AO, metalness MADs
"""
import re
import sys

import numpy as np

sys.path.insert(0, ".")
from pbrnet import data as DT

G = np.load("../data/gstats.npy")
O = np.load("../data/out_stats.npy")
sets = DT.load_sets()
pos = {e["set"]: i for i, e in enumerate(sets)}

print("verify layout against the maps")
for i in (0, 50, 200):
    alb, rough, ao, met = DT.load_arrays(sets[i])
    for c, (name, arr) in enumerate((("r", rough), ("a", ao), ("m", met))):
        u = arr.astype(np.float32) / 255.0
        print(f"  {sets[i]['set'][:26]:26s} {name}  mean {u.mean():.4f} vs col {c} {O[i, c]:.4f}   "
              f"std {u.std():.4f} vs col {3 + c} {O[i, 3 + c]:.4f}   "
              f"mad {np.abs(u - u.mean()).mean():.4f} vs col {6 + c} {O[i, 6 + c]:.4f}")

luma = G[:, 0:3].mean(1)
sat = (G[:, 0:3].max(1) - G[:, 0:3].min(1)) / np.maximum(G[:, 0:3].max(1), 1e-6)
fine = G[:, 3:6].mean(1)
coarse = G[:, 24:27].mean(1)
spread = G[:, 0:3].std(1)
chroma = G[:, 0:3].max(1) / np.maximum(G[:, 0:3].mean(1), 1e-6)
X = np.stack([luma, sat, fine, coarse, spread, chroma], 1).astype(np.float64)


def family(n):
    return re.sub(r"\d.*$", "", n)


fams = sorted(set(family(e["set"]) for e in sets))
labels = []
for kind, off in (("mean", 0), ("std", 3), ("mad", 6)):
    for c, ch in enumerate(("rough", "AO", "metal")):
        labels.append(f"{ch}_{kind}")

print("\nfamily-grouped CV of the 7-parameter prior, per statistic (ratio < 1 beats fold mean)")
print(f"{'statistic':16s}{'prior mse':>12s}{'fold mean mse':>15s}{'ratio':>8s}")
rows = []
for col, lab in enumerate(labels):
    y = O[:, col].astype(np.float64)
    mm, bb = [], []
    for f in fams:
        te = np.array([pos[e["set"]] for e in sets if family(e["set"]) == f])
        tr = np.array([pos[e["set"]] for e in sets if family(e["set"]) != f])
        mu, sd = X[tr].mean(0), X[tr].std(0) + 1e-9
        Z = np.concatenate([(X[tr] - mu) / sd, np.ones((len(tr), 1))], 1)
        w = np.linalg.solve(Z.T @ Z + np.eye(Z.shape[1]), Z.T @ y[tr])
        Zt = np.concatenate([(X[te] - mu) / sd, np.ones((len(te), 1))], 1)
        mm.append(((Zt @ w - y[te]) ** 2).mean())
        bb.append(((y[tr].mean() - y[te]) ** 2).mean())
    rows.append((np.mean(mm) / np.mean(bb), lab, np.mean(mm), np.mean(bb)))
for r, lab, a, b in rows:
    print(f"{lab:16s}{a:12.5f}{b:15.5f}{r:8.3f}")
print("\nbest:", ", ".join(f"{lab} {r:.3f}" for r, lab, _, _ in sorted(rows)[:4]))
print("worst:", ", ".join(f"{lab} {r:.3f}" for r, lab, _, _ in sorted(rows)[-3:]))
