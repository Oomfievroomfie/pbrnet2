"""Fit a nine-output statistics head from the whole-texture statistics, with no material split.

Input: the same 54 whole-texture octave statistics the model already receives (no new plumbing).
Output: the nine per-material statistics in data/out_stats.npy order
        [rough, AO, metal] x [mean, std, MAD].

All 384 materials are training data - that is the protocol here. What keeps this from being a lookup is
capacity and smoothness, not a split: 54 -> 32 -> 16 -> 9 is 2 657 parameters for 384 materials, with
weight decay and transformed targets, so the map is a smooth function of the image statistics rather
than a per-material table. Its usefulness is then measured the way every other candidate is measured:
the sample-level holdout through final_eval, plus looking at the images.
"""
import sys

import numpy as np

sys.path.insert(0, ".")
import torch

torch.set_num_threads(6)
G = np.load("../data/gstats.npy").astype(np.float32)
O = np.load("../data/out_stats.npy").astype(np.float32)
print("features", G.shape, "targets", O.shape)


def fwd(y):
    """Layout is [rough, AO, metal] x [mean, std, MAD]: columns 0..2 are means (logit), 3..8 are
    std/MAD (log). Getting this indexing wrong silently fits the wrong space."""
    z = np.empty_like(y)
    for c in range(9):
        if c < 3:
            p = np.clip(y[:, c], 0.01, 0.99)
            z[:, c] = np.log(p / (1 - p))
        else:
            z[:, c] = np.log(np.clip(y[:, c], 0.004, 2.0))
    return z


def inv(z):
    y = np.empty_like(z)
    for c in range(9):
        if c < 3:
            y[:, c] = 1 / (1 + np.exp(-z[:, c]))
        else:
            y[:, c] = np.exp(z[:, c])
    return y


mu, sd = G.mean(0), G.std(0) + 1e-9
X = torch.tensor((G - mu) / sd)
Z = torch.tensor(fwd(O))
zmu = Z.mean(0)
Zc = Z - zmu

torch.manual_seed(0)
net = torch.nn.Sequential(
    torch.nn.Linear(54, 32), torch.nn.Tanh(),
    torch.nn.Linear(32, 16), torch.nn.Tanh(),
    torch.nn.Linear(16, 9),
)
opt = torch.optim.Adam(net.parameters(), lr=3e-3, weight_decay=1e-3)
sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, 3000)
for step in range(3000):
    opt.zero_grad()
    loss = ((net(X) - Zc) ** 2).mean()
    loss.backward()
    opt.step()
    sched.step()
with torch.no_grad():
    pred = net(X) + zmu

err = (pred - Z).pow(2).mean(0).sqrt()
print(f"training fit, RMSE per statistic in transformed space: {err.numpy().round(3).tolist()}")
raw_pred = inv(pred.numpy())
raw_err = np.abs(raw_pred - O).mean(0)
raw_var = O.std(0)
print("training fit in raw units: MAE / std of the statistic")
for c in range(9):
    print(f"  {'r/a/m'[c % 3]}_{('mean', 'std', 'mad')[c // 3]:5s} MAE {raw_err[c]:.4f}  "
          f"std {raw_var[c]:.4f}  ratio {raw_err[c] / raw_var[c]:.3f}")

np.savez(
    "../data/stathead9.npz",
    mu=mu, sd=sd, zmu=zmu.numpy(),
    w0=net[0].weight.detach().numpy(), b0=net[0].bias.detach().numpy(),
    w1=net[2].weight.detach().numpy(), b1=net[2].bias.detach().numpy(),
    w2=net[4].weight.detach().numpy(), b2=net[4].bias.detach().numpy(),
)
print("saved data/stathead9.npz")
