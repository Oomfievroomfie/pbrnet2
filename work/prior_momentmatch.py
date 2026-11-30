"""Use the generalising prior at inference: scale each set's predicted metalness so its global level
matches the level the prior predicts from the image.

No retraining, no per-material lookup: the prior is a 7-parameter function of six image statistics,
validated at 0.784x the fold mean under family-grouped holdout. alpha controls how hard the match is
(alpha=0 is the model as trained, alpha=1 is full moment matching).
"""
import re
import sys

import numpy as np

sys.path.insert(0, ".")
import torch

from pbrnet import data as DT
from pbrnet import evaluate as EV
from pbrnet import runs as RUN

torch.set_num_threads(6)
G = np.load("../data/gstats.npy")
O = np.load("../data/out_stats.npy")
sets = DT.load_sets()
pos = {e["set"]: i for i, e in enumerate(sets)}

luma = G[:, 0:3].mean(1)
sat = (G[:, 0:3].max(1) - G[:, 0:3].min(1)) / np.maximum(G[:, 0:3].max(1), 1e-6)
fine = G[:, 3:6].mean(1)
coarse = G[:, 24:27].mean(1)
spread = G[:, 0:3].std(1)
chroma = G[:, 0:3].max(1) / np.maximum(G[:, 0:3].mean(1), 1e-6)
X = np.stack([luma, sat, fine, coarse, spread, chroma], 1).astype(np.float64)
y = O[:, 6].astype(np.float64)

# family-grouped CV to report what this prior is worth, then fit on everything for use
def family(n):
    return re.sub(r"\d.*$", "", n)

mse_m, mse_b, nf = [], [], 0
for fam in sorted(set(family(e["set"]) for e in sets)):
    te = np.array([pos[e["set"]] for e in sets if family(e["set"]) == fam])
    tr = np.array([pos[e["set"]] for e in sets if family(e["set"]) != fam])
    mu, sd = X[tr].mean(0), X[tr].std(0) + 1e-9
    Z = np.concatenate([(X[tr] - mu) / sd, np.ones((len(tr), 1))], 1)
    w = np.linalg.solve(Z.T @ Z + np.eye(Z.shape[1]), Z.T @ y[tr])
    Zt = np.concatenate([(X[te] - mu) / sd, np.ones((len(te), 1))], 1)
    mse_m.append(((Zt @ w - y[te]) ** 2).mean())
    mse_b.append(((y[tr].mean() - y[te]) ** 2).mean())
    nf += 1
print(f"family-grouped CV: {np.mean(mse_m):.5f} vs fold mean {np.mean(mse_b):.5f} "
      f"ratio {np.mean(mse_m) / np.mean(mse_b):.3f} over {nf} families")

mu, sd = X.mean(0), X.std(0) + 1e-9
Z = np.concatenate([(X - mu) / sd, np.ones((len(X), 1))], 1)
w = np.linalg.solve(Z.T @ Z + np.eye(Z.shape[1]), Z.T @ y)
prior = np.clip(Z @ w, 0.0, 1.0)
print(f"prior on all materials: mean {prior.mean():.4f} vs target mean {y.mean():.4f}, "
      f"corr {np.corrcoef(prior, y)[0, 1]:.3f}")

points = EV.points_for("hold", DT.make_splits())
tgt = np.concatenate([p["tgt"] for p in points], 0)

for tag in sys.argv[1:]:
    model, cfg = RUN.load_run(tag)
    model.eval()
    desc = EV._descriptors(points, "circular", getattr(model, "needs_stats", False),
                           getattr(model, "needs_colour", False), getattr(model, "needs_texture", False))
    desc = EV.with_stats_head(model, desc, points)
    outs = []
    with torch.no_grad():
        for s in range(0, len(desc), 8192):
            outs.append(model.predict(torch.from_numpy(np.asarray(desc[s : s + 8192], dtype=np.float32))).numpy())
    pred = np.clip(np.concatenate(outs, 0), 0.0, 1.0)
    # per-set spans in the concatenated prediction
    spans, i = [], 0
    for p in points:
        n = len(p["tgt"])
        spans.append((i, i + n, p["entry"]["set"]))
        i += n
    print(f"\n{tag}")
    base_metal = pred[:, 2].copy()
    for alpha in (0.0, 0.25, 0.5, 0.75, 1.0):
        out = pred.copy()
        for a, b, name in spans:
            p_hat = prior[pos[name]]
            m_hat = base_metal[a:b].mean()
            if m_hat > 1e-6 and p_hat > 0:
                out[a:b, 2] = np.clip(base_metal[a:b] * (p_hat / m_hat) ** alpha, 0.0, 1.0)
        err = out - tgt
        mse = (err**2).mean(0)
        print(f"  alpha {alpha:4.2f}: r {mse[0]:.5f}  a {mse[1]:.5f}  m {mse[2]:.5f}  "
              f"mean {mse.mean():.5f}  metal MAE {np.abs(err[:, 2]).mean():.4f}")
