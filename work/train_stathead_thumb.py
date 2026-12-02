"""Retrain the statistics head on the 8x8 thumbnail, because the old one was fitted to the 54 statistics.

`data/stathead9.npz` maps the 54-number per-set statistics to nine per-material output statistics (the
means, stds and MADs of roughness / AO / metalness). Its input is being replaced by the 8x8x3 thumbnail
(192 values), so it is refitted here on that input. Leaving the old one frozen against a different input
would measure the mismatch, not the representation.

Architecture is the one `models.py:head9` implements: tanh MLP, input standardised, means through a logit,
stds and MADs through a log, and the final layer folded so that `head9`'s `z @ w2.T + b2 + zmu` reproduces
the target transform without a multiply.

Two numbers are reported together, because they are different claims: the in-sample fit, and
leave-materials-out (5 folds) - 1.0 means no better than predicting the fold mean.

Usage: python work/train_stathead_thumb.py [--folds 5]
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "work"))
from pbrnet import data as DT  # noqa: E402

HID = (32, 16)
EPOCHS = 1500


def targets():
    """Nine per-set output statistics: means, stds, MADs of rough / AO / metal."""
    out = []
    for e in DT.load_sets():
        _, rough, ao, metal = DT.load_arrays(e)
        t = np.stack([rough, ao, metal], 0).astype(np.float32) / 255.0
        flat = t.reshape(3, -1)
        m = flat.mean(1)
        out.append(np.concatenate([m, flat.std(1), np.abs(flat - m[:, None]).mean(1)]))
    return np.stack(out)


def to_model_space(Y):
    """means -> logit, stds/MADs -> log, then standardise; returns (targets, tmu, tsd)."""
    mean_t = np.log(np.clip(Y[:, :3], 1e-4, 1 - 1e-4) / (1 - np.clip(Y[:, :3], 1e-4, 1 - 1e-4)))
    rest_t = np.log(np.clip(Y[:, 3:], 1e-4, None))
    T = np.concatenate([mean_t, rest_t], 1)
    tmu, tsd = T.mean(0), np.maximum(T.std(0), 1e-6)
    return T, tmu, tsd


def fit_mlp(Xn, Tn, seed=0):
    torch.manual_seed(seed)
    net = torch.nn.Sequential(
        torch.nn.Linear(Xn.shape[1], HID[0]), torch.nn.Tanh(),
        torch.nn.Linear(HID[0], HID[1]), torch.nn.Tanh(),
        torch.nn.Linear(HID[1], 9))
    opt = torch.optim.Adam(net.parameters(), lr=3e-3, weight_decay=1e-3)
    xb = torch.from_numpy(Xn).float()
    yb = torch.from_numpy(Tn).float()
    for _ in range(EPOCHS):
        opt.zero_grad()
        ((net(xb) - yb) ** 2).mean().backward()
        opt.step()
    return net


def decode(z):
    """Model space -> statistics, clamped to representable ranges (see the note in predict())."""
    out = np.concatenate([1.0 / (1.0 + np.exp(-z[:, :3])), np.exp(z[:, 3:])], 1)
    out[:, :3] = np.clip(out[:, :3], 0.0, 1.0)
    out[:, 3:] = np.clip(out[:, 3:], 0.0, 0.5)
    return out


def predict(net, Xn, tmu, tsd):
    with torch.no_grad():
        z = net(torch.from_numpy(Xn).float()).numpy() * tsd + tmu
    return decode(z)


def augment_thumb(X, rng, tint_p=0.5, p=0.5):
    """Apply the training photometric chain to a block of thumbnails, row by row.

    The chain is the one `work/tg_train.py:build_batch` applies to the sampled colours and to the thumbnail:
    per-channel tint, global gain, a hue rotation about the grey axis, a saturation scale, then a gamma,
    clipped to [0, 1] at each step. Distributions match: tint U(0.8, 1.2), gain U(0.55, 1.5), hue U(-25, 25)
    degrees, saturation U(0.4, 1.6), gamma U(0.4, 2.5), each at p = 0.5.
    """
    n = len(X)
    npx = X.shape[1] // 3                                # box count: 16 for 4x4, 64 for 8x8
    out = X.reshape(n, npx, 3).copy()
    # tint
    m = rng.random(n) < tint_p
    if m.any():
        out[m] *= rng.uniform(0.8, 1.2, size=(int(m.sum()), 3)).astype(np.float32)[:, None, :]
        out[m] = np.clip(out[m], 0, 1)
    # gain
    m = rng.random(n) < p
    if m.any():
        out[m] *= rng.uniform(0.55, 1.5, size=(int(m.sum()), 1, 1)).astype(np.float32)
        out[m] = np.clip(out[m], 0, 1)
    # hue
    m = rng.random(n) < p
    if m.any():
        deg = rng.uniform(-25.0, 25.0, size=int(m.sum()))
        c, s = np.cos(np.deg2rad(deg)).astype(np.float32), np.sin(np.deg2rad(deg)).astype(np.float32)
        J = np.full((3, 3), 1.0 / 3.0, np.float32)
        K = np.array([[0.0, 1.0, -1.0], [-1.0, 0.0, 1.0], [1.0, -1.0, 0.0]], np.float32) / np.sqrt(3.0)
        A = c[:, None, None] * np.eye(3, dtype=np.float32) + (1 - c)[:, None, None] * J + s[:, None, None] * K
        out[m] = np.clip(np.einsum("bij,bnj->bni", A, out[m]), 0, 1)
    # saturation
    m = rng.random(n) < p
    if m.any():
        sat = rng.uniform(0.4, 1.6, size=int(m.sum())).astype(np.float32)
        w = np.array([0.299, 0.587, 0.114], np.float32)
        A = sat[:, None, None] * np.eye(3, dtype=np.float32) + (1 - sat)[:, None, None] * w[None, None, :]
        out[m] = np.clip(np.einsum("bij,bnj->bni", A, out[m]), 0, 1)
    # gamma
    m = rng.random(n) < p
    if m.any():
        out[m] = np.clip(out[m] ** rng.uniform(0.4, 2.5, size=(int(m.sum()), 1, 1)).astype(np.float32), 0, 1)
    return out.reshape(n, -1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--thumb", default="data/thumb8.npy")
    ap.add_argument("--scale", type=int, default=0)
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--aug", type=int, default=8, help="augmentation draws per (set, scale, bake)")
    ap.add_argument("--out", default="data/stathead_thumb8.npz")
    a = ap.parse_args()

    T = np.load(ROOT / a.thumb).astype(np.float32)      # (nsets, 3 scales, 2 bakes, S, S, 3)
    nval = int(np.prod(T.shape[3:]))                     # S*S*3: 48 for a 4x4 thumbnail, 192 for 8x8
    # Every (scale, bake) combination the trainer can hand the head, not just scale 1 plain, AND every
    # photometric augmentation: at training time the head is fed the *augmented* thumbnail, because the
    # thumbnail input the gate and the head both read has been through the same per-pixel chain as the
    # sampled colours. Fitting it on clean thumbnails only would leave it extrapolating on tinted, gained
    # and gamma'd inputs - its exp() output then leaves the range the trunk was built for, which is what
    # diverged the first two launches.
    Xc = T.reshape(-1, nval)                              # (set, scale, bake) -> rows, set-major
    Y = targets()
    Y = np.repeat(Y, T.shape[1] * T.shape[2], axis=0)   # the same per-set targets for each variant
    rng = np.random.default_rng(1234)
    reps = a.aug
    Xs, Ys = [], []
    for r in range(reps):
        Xs.append(augment_thumb(Xc, rng) if r else Xc)
        Ys.append(Y)
    X = np.concatenate(Xs, 0)
    Y = np.concatenate(Ys, 0)
    print(f"thumbnail {T.shape} -> X {X.shape} ({T.shape[1]} scales x {T.shape[2]} bakes x "
          f"{reps} augmentation draws); targets {Y.shape}")
    assert len(X) == len(Y), (len(X), len(Y))

    mu, sd = X.mean(0), np.maximum(X.std(0), 1e-6)
    Xn = (X - mu) / sd
    Tz, tmu, tsd = to_model_space(Y)
    Tn = (Tz - tmu) / tsd
    sd_y = np.maximum(Y.std(0), 1e-9)

    net = fit_mlp(Xn, Tn)
    ins = float((np.abs(predict(net, Xn, tmu, tsd) - Y) / sd_y).mean())

    nvar = T.shape[1] * T.shape[2]                 # scales x bakes, the variants of one set
    nsets = len(T)
    rows_per_rep = nsets * nvar
    rng = np.random.default_rng(0)
    perm = rng.permutation(nsets)
    cv = []
    for f in range(a.folds):
        # hold out *sets*: every variant and every augmentation draw of a held-out set is scored, none of
        # them trained on, so this is a material split rather than a variant or draw split
        te_sets = perm[f::a.folds]
        tr_sets = np.setdiff1d(perm, te_sets)

        def rows_for(sets_):
            base = (sets_[:, None] * nvar + np.arange(nvar)[None, :]).reshape(-1)
            return np.concatenate([base + r * rows_per_rep for r in range(reps)])

        te, tr = rows_for(te_sets), rows_for(tr_sets)
        mt, st = Xn[tr].mean(0), np.maximum(Xn[tr].std(0), 1e-6)
        nf = fit_mlp((Xn[tr] - mt) / st, Tn[tr])
        pred = predict(nf, (Xn[te] - mt) / st, tmu, tsd)
        cv.append(np.abs(pred - Y[te]) / sd_y)
    cvf = float(np.concatenate(cv, 0).mean())
    print(f"  in-sample MAE/sd {ins:.3f}    leave-materials-out MAE/sd {cvf:.3f}   "
          f"(1.0 = no better than the fold mean)")

    # fold the target standardisation into the last layer so head9's `z@w2.T + b2 + zmu` is enough
    w2 = net[4].weight.detach().numpy().astype(np.float32) * tsd[:, None]
    b2 = net[4].bias.detach().numpy().astype(np.float32) * tsd
    np.savez(ROOT / a.out,
             mu=mu.astype(np.float32), sd=sd.astype(np.float32), zmu=tmu.astype(np.float32),
             w0=net[0].weight.detach().numpy().astype(np.float32),
             b0=net[0].bias.detach().numpy().astype(np.float32),
             w1=net[2].weight.detach().numpy().astype(np.float32),
             b1=net[2].bias.detach().numpy().astype(np.float32),
             w2=w2, b2=b2)
    print(f"wrote {ROOT / a.out}")

    # round-trip the saved file through the same arithmetic head9 uses, and check it against predict(),
    # not against the targets - the gap to the targets is the model's fit, which is a different number
    ck = np.load(ROOT / a.out)
    z = (X[:16] - ck["mu"]) / ck["sd"]
    z = np.tanh(z @ ck["w0"].T + ck["b0"])
    z = np.tanh(z @ ck["w1"].T + ck["b1"])
    z = z @ ck["w2"].T + ck["b2"] + ck["zmu"]
    back = decode(z)
    ref = predict(net, Xn[:16], tmu, tsd)
    err = float(np.abs(back - ref).max())
    print(f"  saved file vs predict() through head9's arithmetic: max |diff| {err:.2e} on 16 sets")
    assert err < 1e-5, err
    return 0


if __name__ == "__main__":
    sys.exit(main())
