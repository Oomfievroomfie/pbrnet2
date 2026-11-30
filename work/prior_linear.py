"""A statistics prior that cannot memorise: tiny feature set, tiny model, leave-materials-out CV.

The failed prior was a conv net over a 32x32 thumbnail predicting nine per-material statistics; with
384 materials and ~9k parameters it can key on material identity, and its cross-validated error was
1.27x the fold mean, i.e. worse than a constant.

This one is deliberately incapable of that: a handful of physically motivated numbers from the image
(achromacy, fine-texture energy, brightness, colour spread) into a model with a few parameters, judged
by leave-materials-out CV against the fold-mean baseline. If it cannot beat the fold mean, it is not a
prior.
"""
import sys

import numpy as np

sys.path.insert(0, ".")
import torch

from pbrnet import data as DT

G = np.load("../data/gstats.npy")       # per octave: mean RGB, std RGB
O = np.load("../data/out_stats.npy")    # per channel: mean, std, MAD
N = len(G)

luma = G[:, 0:3].mean(1)
sat = (G[:, 0:3].max(1) - G[:, 0:3].min(1)) / np.maximum(G[:, 0:3].max(1), 1e-6)
fine = G[:, 3:6].mean(1)                # fine-scale colour variation
coarse_luma = G[:, 24:27].mean(1)       # step-32 octave brightness
spread = G[:, 0:3].std(1)               # how far the channels are apart
chroma_ratio = G[:, 0:3].max(1) / np.maximum(G[:, 0:3].mean(1), 1e-6)

FEATS = {
    "luma": luma,
    "saturation": sat,
    "fine_energy": fine,
    "coarse_luma": coarse_luma,
    "channel_spread": spread,
    "chroma_ratio": chroma_ratio,
}
names = list(FEATS)
X = np.stack([FEATS[k] for k in names], 1).astype(np.float64)
y_mean = O[:, 6].astype(np.float64)
y_std = O[:, 7].astype(np.float64)

print(f"{N} materials, {X.shape[1]} features: {', '.join(names)}")
for k, j in ((n, i) for i, n in enumerate(names)):
    print(f"  corr({k:15s}, metalness mean) = {np.corrcoef(X[:, j], y_mean)[0, 1]:+.3f}")


def ridge_fit(Xtr, ytr, lam):
    mu, sd = Xtr.mean(0), Xtr.std(0) + 1e-9
    Z = (Xtr - mu) / sd
    Z = np.concatenate([Z, np.ones((len(Z), 1))], 1)
    w = np.linalg.solve(Z.T @ Z + lam * np.eye(Z.shape[1]), Z.T @ ytr)
    return mu, sd, w


def ridge_pred(mu, sd, w, Xte):
    Z = (Xte - mu) / sd
    Z = np.concatenate([Z, np.ones((len(Z), 1))], 1)
    return Z @ w


def mlp_fit(Xtr, ytr, hidden=4, epochs=4000, seed=0):
    torch.manual_seed(seed)
    net = torch.nn.Sequential(torch.nn.Linear(Xtr.shape[1], hidden), torch.nn.Tanh(),
                              torch.nn.Linear(hidden, 1))
    opt = torch.optim.Adam(net.parameters(), lr=0.02)
    xt = torch.tensor(Xtr, dtype=torch.float32)
    yt = torch.tensor(ytr[:, None], dtype=torch.float32)
    for _ in range(epochs):
        opt.zero_grad()
        loss = ((net(xt) - yt) ** 2).mean()
        loss.backward()
        opt.step()
    return net


def cv(make_fit, predict, y, k=5, seed=0):
    rng = np.random.default_rng(seed)
    idx = rng.permutation(N)
    folds = np.array_split(idx, k)
    mse_m, mse_base, per = [], [], []
    for f in folds:
        tr = np.setdiff1d(idx, f)
        fit = make_fit(X[tr], y[tr])
        p = predict(fit, X[f])
        mse_m.append(((p - y[f]) ** 2).mean())
        mse_base.append(((y[tr].mean() - y[f]) ** 2).mean())
        per.append((mse_m[-1], mse_base[-1]))
    return np.mean(mse_m), np.mean(mse_base), per


for target, y in (("metalness mean", y_mean), ("metalness std", y_std)):
    print(f"\ntarget: {target}   (fold-mean baseline MSE is what has to be beaten)")
    best = None
    for lam in (1e-3, 1e-2, 1e-1, 1.0, 10.0):
        a, b, per = cv(lambda Xtr, ytr, l=lam: ridge_fit(Xtr, ytr, l),
                       lambda f, Xte: ridge_pred(*f, Xte), y)
        ratio = a / b
        print(f"  ridge lam {lam:<6g}  cv {a:.5f}  baseline {b:.5f}  ratio {ratio:.3f}")
        if best is None or ratio < best[0]:
            best = (ratio, lam)
    net1, net2, _ = None, None, None
    a, b, per = cv(lambda Xtr, ytr: mlp_fit(Xtr, ytr, hidden=4, seed=0),
                   lambda net, Xte: net(torch.tensor(Xte, dtype=torch.float32)).detach().numpy()[:, 0], y)
    print(f"  tiny MLP h=4    cv {a:.5f}  baseline {b:.5f}  ratio {a / b:.3f}")
    a, b, per = cv(lambda Xtr, ytr: mlp_fit(Xtr, ytr, hidden=8, epochs=4000, seed=1),
                   lambda net, Xte: net(torch.tensor(Xte, dtype=torch.float32)).detach().numpy()[:, 0], y)
    print(f"  tiny MLP h=8    cv {a:.5f}  baseline {b:.5f}  ratio {a / b:.3f}")
    print(f"  best ridge ratio {best[0]:.3f} at lam {best[1]:g}")
