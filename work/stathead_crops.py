"""A nine-output statistics head trained and validated on crops, never on held-out materials.

Every one of the 384 materials is present in training in every fold. The split is over samples: random
crops and scales of the same materials, which is the only split this project permits.

Per crop:
  input  = multi-scale colour statistics of that crop (mean/std of RGB at four scales, saturation,
           channel spread, plus the same at a coarser window) - ~30 numbers
  target = the nine statistics of the three target maps *within that crop*
           [rough, AO, metal] x [mean, std, MAD]

The head therefore learns "what do the output statistics of this patch look like, given what this patch
looks like", which is a per-sample question. At inference a material's statistics are obtained by
averaging the head over its crops.
"""
import sys

import numpy as np

sys.path.insert(0, ".")
from pbrnet import data as DT

rng = np.random.default_rng(0)
sets = DT.load_sets()
CROPS_PER_SET = 96
CROP = 32


def crop_features(alb, y0, x0, s):
    """Multi-scale colour statistics of one crop."""
    patch = alb[y0:y0 + s, x0:x0 + s].astype(np.float32) / 255.0
    feats = []
    cur = patch
    for _ in range(4):
        if cur.shape[0] < 2:
            break
        m = cur.reshape(-1, 3).mean(0)
        sd = cur.reshape(-1, 3).std(0)
        mx, mn = m.max(), m.min()
        feats += [m[0], m[1], m[2], sd[0], sd[1], sd[2],
                  (mx - mn) / max(mx, 1e-6), m.std(), mx / max(m.mean(), 1e-6)]
        h, w = cur.shape[0] // 2, cur.shape[1] // 2
        cur = cur[: h * 2, : w * 2].reshape(h, 2, w, 2, 3).mean((1, 3))
    while len(feats) < 36:
        feats.append(0.0)
    return np.array(feats, dtype=np.float32)


def crop_targets(rough, ao, met, y0, x0, s):
    out = []
    for arr in (rough, ao, met):
        u = arr[y0:y0 + s, x0:x0 + s].astype(np.float32) / 255.0
        out += [u.mean(), u.std(), np.abs(u - u.mean()).mean()]
    return np.array(out, dtype=np.float32)


X, Y, which = [], [], []
for k, e in enumerate(sets):
    alb, rough, ao, met = DT.load_arrays(e)
    H, W = rough.shape
    for _ in range(CROPS_PER_SET):
        s = CROP * int(rng.choice([1, 2, 4]))
        if s > min(H, W):
            s = CROP
        y0 = int(rng.integers(0, max(1, H - s + 1)))
        x0 = int(rng.integers(0, max(1, W - s + 1)))
        X.append(crop_features(alb, y0, x0, s))
        Y.append(crop_targets(rough, ao, met, y0, x0, s))
        which.append(k)
    if (k + 1) % 64 == 0:
        print(f"  {k + 1}/{len(sets)} materials, {len(X)} crops", flush=True)

X = np.stack(X)
Y = np.stack(Y)
which = np.array(which)
print(f"crops {X.shape}, targets {Y.shape}, materials {len(np.unique(which))}")

# transformed targets: means via logit, std/MAD via log
def fwd(y):
    z = np.empty_like(y)
    for c in range(9):
        if c % 3 == 0:
            p = np.clip(y[:, c], 0.01, 0.99)
            z[:, c] = np.log(p / (1 - p))
        else:
            z[:, c] = np.log(np.clip(y[:, c], 0.004, 2.0))
    return z


Z = fwd(Y)
np.savez("../data/crops.npz", X=X, Z=Z, which=which)
print("saved data/crops.npz")
mu_x, sd_x = X.mean(0), X.std(0) + 1e-9
Xn = (X - mu_x) / sd_x
LABELS = [f"{ch}_{kind}" for kind in ("mean", "std", "mad") for ch in ("rough", "AO", "metal")]


def ridge(lam):
    def fit(Xt, Zt):
        A = np.concatenate([Xt, np.ones((len(Xt), 1))], 1)
        return np.linalg.solve(A.T @ A + lam * np.eye(A.shape[1]), A.T @ Zt), A, Zt

    def pred(m, Xv):
        W, _, _ = m
        A = np.concatenate([Xv, np.ones((len(Xv), 1))], 1)
        return A @ W

    return fit, pred


def mlp(hidden=32, wd=1e-3, epochs=1500, lr=3e-3):
    import torch

    def fit(Xt, Zt):
        torch.manual_seed(0)
        net = torch.nn.Sequential(torch.nn.Linear(Xt.shape[1], hidden), torch.nn.Tanh(),
                                  torch.nn.Linear(hidden, hidden), torch.nn.Tanh(),
                                  torch.nn.Linear(hidden, 9))
        opt = torch.optim.Adam(net.parameters(), lr=lr, weight_decay=wd)
        xt = torch.tensor(Xt, dtype=torch.float32)
        zt = torch.tensor(Zt, dtype=torch.float32)
        for _ in range(epochs):
            opt.zero_grad()
            loss = ((net(xt) - zt) ** 2).mean()
            loss.backward()
            opt.step()
        return net

    def pred(net, Xv):
        with torch.no_grad():
            return net(torch.tensor(Xv, dtype=torch.float32)).numpy()

    return fit, pred


def knn(k=24, gamma=None):
    def fit(Xt, Zt):
        return Xt, Zt

    def pred(m, Xv):
        Xt, Zt = m
        d2 = ((Xv[:, None, :] - Xt[None, :, :]) ** 2).sum(-1)
        idx = np.argsort(d2, axis=1)[:, :k]
        return Zt[idx].mean(1)

    return fit, pred


MODELS = {
    "ridge 1e2": ridge(100.0),
    "ridge 1e3": ridge(1000.0),
    "ridge 1e4": ridge(1e4),
    "mlp h32 wd1e-3": mlp(32, 1e-3),
    "mlp h32 wd1e-2": mlp(32, 1e-2),
}

print("\nsample-level 5-fold over crops (all 384 materials in every training set)")
print(f"{'model':18s}{'overall':>9s}   per-statistic ratios")
order = rng.permutation(len(X))
folds = np.array_split(order, 5)
for name, (fit, pred) in MODELS.items():
    mse = np.zeros(9)
    base = np.zeros(9)
    n = 0
    for f in folds:
        tr = np.setdiff1d(order, f)
        m = fit(Xn[tr], Z[tr])
        p = pred(m, Xn[f])
        mse += ((p - Z[f]) ** 2).sum(0)
        base += ((Z[tr].mean(0) - Z[f]) ** 2).sum(0)
        n += len(f)
    mse /= n
    base /= n
    print(f"{name:18s}{mse.sum() / base.sum():9.3f}   "
          + " ".join(f"{v:.2f}" for v in (mse / base)))

# the same head asked to reproduce MATERIAL statistics: average its predictions over a material's crops
print("\nsame models, evaluated on material-level statistics (mean of crop predictions)")
mat_pred = {}
for name, (fit, pred) in MODELS.items():
    m = fit(Xn, Z)
    p = pred(m, Xn)
    agg = np.stack([p[which == k].mean(0) for k in range(len(sets))])
    tgt = np.stack([Z[which == k].mean(0) for k in range(len(sets))])
    err = ((agg - tgt) ** 2).mean(0)
    van = ((tgt - tgt.mean(0)) ** 2).mean(0)
    print(f"  {name:18s} mean-ratio {err.sum() / van.sum():7.3f}   "
          + " ".join(f"{v:.2f}" for v in (err / van)))
