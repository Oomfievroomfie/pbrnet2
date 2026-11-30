"""Fit the generalising prevalence prior and save its fixed linear form for the model to use.

Features are linear combinations of the 54 whole-texture statistics the model already receives, so the
prior can be computed inside the network from its own input with no new plumbing.
"""
import re
import sys

import numpy as np

sys.path.insert(0, ".")
from pbrnet import data as DT

G = np.load("../data/gstats.npy")
O = np.load("../data/out_stats.npy")
sets = DT.load_sets()

# feature construction as a fixed 6 x 54 matrix over gstats:
#   luma          = mean of octave-0 RGB means            (cols 0..2)
#   saturation    = (max - min) / max of octave-0 means   (cols 0..2, nonlinear)
#   fine_energy   = mean of octave-0 RGB stds             (cols 3..5)
#   coarse_luma   = mean of octave-4 RGB means            (cols 24..26)
#   channel_spread= std of octave-0 RGB means             (cols 0..2)
#   chroma_ratio  = max / mean of octave-0 RGB means      (cols 0..2)
# The first and fourth are linear; the rest are not, so they are computed in numpy here and the model
# will recompute them with the same formulas in torch.
def feats(g):
    luma = g[:, 0:3].mean(1)
    sat = (g[:, 0:3].max(1) - g[:, 0:3].min(1)) / np.maximum(g[:, 0:3].max(1), 1e-6)
    fine = g[:, 3:6].mean(1)
    coarse = g[:, 24:27].mean(1)
    spread = g[:, 0:3].std(1)
    chroma = g[:, 0:3].max(1) / np.maximum(g[:, 0:3].mean(1), 1e-6)
    return np.stack([luma, sat, fine, coarse, spread, chroma], 1).astype(np.float64)


X = feats(G)
y = O[:, 6].astype(np.float64)
mu, sd = X.mean(0), X.std(0) + 1e-9
Z = np.concatenate([(X - mu) / sd, np.ones((len(X), 1))], 1)
w = np.linalg.solve(Z.T @ Z + np.eye(Z.shape[1]), Z.T @ y)
p = np.clip(Z @ w, 0.0, 1.0)

# report the family-grouped CV one more time, since it is the acceptance test for this file
pos = {e["set"]: i for i, e in enumerate(sets)}
fam = lambda n: re.sub(r"\d.*$", "", n)  # noqa: E731
mse_m, mse_b = [], []
for f in sorted(set(fam(e["set"]) for e in sets)):
    te = np.array([pos[e["set"]] for e in sets if fam(e["set"]) == f])
    tr = np.array([pos[e["set"]] for e in sets if fam(e["set"]) != f])
    m_, s_ = X[tr].mean(0), X[tr].std(0) + 1e-9
    Zt = np.concatenate([(X[tr] - m_) / s_, np.ones((len(tr), 1))], 1)
    wt = np.linalg.solve(Zt.T @ Zt + np.eye(Zt.shape[1]), Zt.T @ y[tr])
    Zv = np.concatenate([(X[te] - m_) / s_, np.ones((len(te), 1))], 1)
    mse_m.append(((Zv @ wt - y[te]) ** 2).mean())
    mse_b.append(((y[tr].mean() - y[te]) ** 2).mean())
print(f"family-grouped CV ratio {np.mean(mse_m) / np.mean(mse_b):.3f} "
      f"(prior {np.mean(mse_m):.5f} vs fold mean {np.mean(mse_b):.5f})")

np.savez(
    "../data/prior_ridge.npz",
    mu=mu.astype(np.float32),
    sd=sd.astype(np.float32),
    w=w.astype(np.float32),
    feat_mean=X.astype(np.float32).mean(0),
    cv_ratio=np.float32(np.mean(mse_m) / np.mean(mse_b)),
)
print(f"saved data/prior_ridge.npz   prior mean {p.mean():.4f}  target mean {y.mean():.4f}  "
      f"corr {np.corrcoef(p, y)[0, 1]:.3f}")
