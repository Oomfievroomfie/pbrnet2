"""Is the 0.72 CV real, or are sibling texture families leaking across folds?"""
import re
import sys

import numpy as np

sys.path.insert(0, ".")
from pbrnet import data as DT

G = np.load("../data/gstats.npy")
O = np.load("../data/out_stats.npy")
sets = DT.load_sets()
names = [e["set"] for e in sets]
N = len(G)

luma = G[:, 0:3].mean(1)
sat = (G[:, 0:3].max(1) - G[:, 0:3].min(1)) / np.maximum(G[:, 0:3].max(1), 1e-6)
fine = G[:, 3:6].mean(1)
coarse = G[:, 24:27].mean(1)
spread = G[:, 0:3].std(1)
chroma = G[:, 0:3].max(1) / np.maximum(G[:, 0:3].mean(1), 1e-6)
X = np.stack([luma, sat, fine, coarse, spread, chroma], 1).astype(np.float64)
y = O[:, 6].astype(np.float64)


def family(name, how):
    if how == "digit":
        return re.sub(r"\d.*$", "", name)
    if how == "two_tokens":
        return "_".join(name.replace("#", "_").split("_")[:2])
    return name


def ridge_cv(X, y, groups, lam=1.0):
    uniq = sorted(set(groups))
    mse_m, mse_b = [], []
    for g in uniq:
        te = np.array([i for i in range(len(y)) if groups[i] == g])
        tr = np.array([i for i in range(len(y)) if groups[i] != g])
        if len(te) == 0 or len(tr) < 10:
            continue
        mu, sd = X[tr].mean(0), X[tr].std(0) + 1e-9
        Z = np.concatenate([(X[tr] - mu) / sd, np.ones((len(tr), 1))], 1)
        w = np.linalg.solve(Z.T @ Z + lam * np.eye(Z.shape[1]), Z.T @ y[tr])
        Zt = np.concatenate([(X[te] - mu) / sd, np.ones((len(te), 1))], 1)
        mse_m.append(((Zt @ w - y[te]) ** 2).mean())
        mse_b.append(((y[tr].mean() - y[te]) ** 2).mean())
    return float(np.mean(mse_m)), float(np.mean(mse_b)), len(uniq)


for how in ("row", "digit", "two_tokens"):
    if how == "row":
        groups = [str(i) for i in range(N)]
    else:
        groups = [family(n, how) for n in names]
    a, b, nf = ridge_cv(X, y, groups)
    print(f"{how:12s} folds {nf:4d}  cv {a:.5f}  fold-mean baseline {b:.5f}  ratio {a / b:.3f}")

print("\nlargest families (digit key):")
from collections import Counter

c = Counter(family(n, "digit") for n in names)
for k, v in c.most_common(8):
    print(f"  {k!r:28s} {v} sets")
print(f"families: {len(c)}, singletons: {sum(1 for v in c.values() if v == 1)}")
