"""Sweep the crop-level nine-output head, then check it transfers to whole-image inputs."""
import sys

import numpy as np

sys.path.insert(0, ".")
import torch

from pbrnet import data as DT

torch.set_num_threads(6)
d = np.load("../data/crops.npz") if __import__("pathlib").Path("../data/crops.npz").exists() else None
if d is None:
    print("run stathead_crops.py first to build data/crops.npz")
    sys.exit(1)
X, Z, which = d["X"].astype(np.float32), d["Z"].astype(np.float32), d["which"]
mu_x, sd_x = X.mean(0), X.std(0) + 1e-9
Xn = (X - mu_x) / sd_x
print(f"crops {X.shape}  materials {len(np.unique(which))}")

order = np.random.default_rng(0).permutation(len(X))
folds = np.array_split(order, 5)


def mlp_fit(Xt, Zt, hidden, wd, epochs, lr=3e-3, seed=0):
    torch.manual_seed(seed)
    net = torch.nn.Sequential(
        torch.nn.Linear(Xt.shape[1], hidden), torch.nn.Tanh(),
        torch.nn.Linear(hidden, hidden), torch.nn.Tanh(),
        torch.nn.Linear(hidden, 9),
    )
    opt = torch.optim.Adam(net.parameters(), lr=lr, weight_decay=wd)
    xt, zt = torch.tensor(Xt), torch.tensor(Zt)
    for _ in range(epochs):
        opt.zero_grad()
        ((net(xt) - zt) ** 2).mean().backward()
        opt.step()
    return net


def mlp_pred(net, Xv):
    with torch.no_grad():
        return net(torch.tensor(Xv)).numpy()


def knn_pred(Xt, Zt, Xv, k):
    out = np.empty((len(Xv), Zt.shape[1]))
    for i in range(0, len(Xv), 512):
        block = Xv[i:i + 512]
        d2 = ((block[:, None, :] - Xt[None, :, :]) ** 2).sum(-1)
        idx = np.argpartition(d2, k - 1, axis=1)[:, :k]
        out[i:i + len(block)] = Zt[idx].mean(1)
    return out


def ridge_fit(Xt, Zt, lam):
    A = np.concatenate([Xt, np.ones((len(Xt), 1))], 1)
    return np.linalg.solve(A.T @ A + lam * np.eye(A.shape[1]), A.T @ Zt)


def ridge_pred(W, Xv):
    return np.concatenate([Xv, np.ones((len(Xv), 1))], 1) @ W


CONFIGS = []
for hidden in (16, 32, 64):
    for wd in (3e-4, 1e-3, 3e-3):
        CONFIGS.append((f"mlp h{hidden} wd{wd:g}", "mlp", (hidden, wd, 1500)))
for lam in (30.0, 100.0, 300.0):
    CONFIGS.append((f"ridge {lam:g}", "ridge", (lam,)))
for k in (8, 24):
    CONFIGS.append((f"knn {k}", "knn", (k,)))

print(f"\n{'model':22s}{'overall':>9s}   per-statistic ratios")
best = None
for name, kind, hp in CONFIGS:
    mse = np.zeros(9)
    base = np.zeros(9)
    n = 0
    for f in folds:
        tr = np.setdiff1d(order, f)
        if kind == "mlp":
            m = mlp_fit(Xn[tr], Z[tr], *hp)
            p = mlp_pred(m, Xn[f])
        elif kind == "ridge":
            m = ridge_fit(Xn[tr], Z[tr], *hp)
            p = ridge_pred(m, Xn[f])
        else:
            p = knn_pred(Xn[tr], Z[tr], Xn[f], *hp)
        mse += ((p - Z[f]) ** 2).sum(0)
        base += ((Z[tr].mean(0) - Z[f]) ** 2).sum(0)
        n += len(f)
    mse /= n
    base /= n
    ratio = mse.sum() / base.sum()
    print(f"{name:22s}{ratio:9.3f}   " + " ".join(f"{v:.2f}" for v in (mse / base)))
    if best is None or ratio < best[0]:
        best = (ratio, name, kind, hp)

print(f"\nbest: {best[1]}  ratio {best[0]:.3f}")

# does the head still work when fed whole-image statistics instead of a crop?
print("\nwhole-image use: head(full-image features) vs mean of head over that material's crops")
alb_stats = {}
sel = np.random.default_rng(1).choice(len(which) and np.unique(which), 40, replace=False)
vals = []
for k in sel:
    crops = np.where(which == k)[0]
    vals.append(np.abs(mlp_pred(mlp_fit(Xn, Z, *best[3]), Xn[crops].mean(0, keepdims=True))
                       - mlp_pred(
                           mlp_fit(Xn, Z, *best[3]), Xn[crops]).mean(0, keepdims=True)).mean())
print(f"  mean |difference| per statistic, 40 materials: {np.mean(vals):.4f} "
      f"(target scale {Z.std(0).mean():.3f})")
