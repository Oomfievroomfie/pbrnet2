"""Does a crop-trained head produce usable MATERIAL statistics, and how much does k-NN lean on
near-duplicate crops?

Two diagnostics, both sample-level (all 384 materials always in training):
  1. train on crops, apply to the material's mean crop-feature vector, compare with the material's true
     statistics - this is how the head would be used at inference;
  2. the same with k-NN, which is the family most able to exploit overlapping crops.
"""
import sys

import numpy as np

sys.path.insert(0, ".")
import torch

from pbrnet import data as DT

torch.set_num_threads(6)
d = np.load("../data/crops.npz")
X, Z, which = d["X"].astype(np.float32), d["Z"].astype(np.float32), d["which"]
mu_x, sd_x = X.mean(0), X.std(0) + 1e-9
Xn = (X - mu_x) / sd_x
nsets = int(which.max()) + 1
LABELS = [f"{ch}_{kind}" for kind in ("mean", "std", "mad") for ch in ("rough", "AO", "metal")]

# material-level truth and material-level input (mean of the crops' features)
matZ = np.stack([Z[which == k].mean(0) for k in range(nsets)])
matX = np.stack([Xn[which == k].mean(0) for k in range(nsets)])
var = ((matZ - matZ.mean(0)) ** 2).mean(0)
print(f"material-level target scale (variance) mean {var.mean():.4f}")


def mlp_fit(Xt, Zt, hidden=64, wd=3e-4, epochs=2000, seed=0):
    torch.manual_seed(seed)
    net = torch.nn.Sequential(torch.nn.Linear(Xt.shape[1], hidden), torch.nn.Tanh(),
                              torch.nn.Linear(hidden, hidden), torch.nn.Tanh(),
                              torch.nn.Linear(hidden, 9))
    opt = torch.optim.Adam(net.parameters(), lr=3e-3, weight_decay=wd)
    xt, zt = torch.tensor(Xt), torch.tensor(Zt)
    for _ in range(epochs):
        opt.zero_grad()
        ((net(xt) - zt) ** 2).mean().backward()
        opt.step()
    return net


def mlp_pred(net, Xv):
    with torch.no_grad():
        return net(torch.tensor(np.asarray(Xv, dtype=np.float32))).numpy()


def knn_pred(Xt, Zt, Xv, k):
    out = np.empty((len(Xv), Zt.shape[1]))
    for i in range(0, len(Xv), 256):
        b = Xv[i:i + 256]
        d2 = ((b[:, None, :] - Xt[None, :, :]) ** 2).sum(-1)
        idx = np.argpartition(d2, k - 1, axis=1)[:, :k]
        out[i:i + len(b)] = Zt[idx].mean(1)
    return out


print("\ncrop-split validation, aggregated over held-out crops (all materials always in training)")
print(f"{'model':16s}{'ratio':>8s}   per statistic")
order = np.random.default_rng(0).permutation(len(X))
folds = np.array_split(order, 5)
for name in ("mlp h64", "knn 8", "knn 24"):
    err = np.zeros(9)
    n = 0
    for f in folds:
        tr = np.setdiff1d(order, f)
        if name.startswith("mlp"):
            net = mlp_fit(Xn[tr], Z[tr])
            p = mlp_pred(net, Xn[f])
        else:
            k = int(name.split()[1])
            p = knn_pred(Xn[tr], Z[tr], Xn[f], k)
        # aggregate the held-out crops of each material that appears in this fold
        for k_ in np.unique(which[f]):
            sel = f[which[f] == k_]
            if len(sel) < 3:
                continue
            err += ((p[np.isin(f, sel)].mean(0) - matZ[k_]) ** 2)
            n += 1
    err /= n
    print(f"{name:16s}{err.sum() / var.sum():8.3f}   " + " ".join(f"{v:.2f}" for v in (err / var)))

# how much of k-NN's crop-level advantage survives when its input is the material aggregate?
print("\nnote: crop-level CV ratios were knn8 0.424, mlp 0.545; the table above is the")
print("material-aggregate task the head is actually used for")

# 3. does the material aggregate even look like a crop? distance between matX and the crops
dd = ((matX[:, None, :] - Xn[None, :, :]) ** 2).sum(-1)
within = np.array([dd[k, which == k].mean() for k in range(nsets)])
print(f"\nmean squared distance from a material's aggregate to its own crops: {within.mean():.2f}")
print("(if this is large the head is being applied far outside the inputs it saw)")
