"""A nine-output statistics head that generalises: several model families, nested family-grouped CV.

Targets are the nine per-material statistics of the three output maps, in the order found in
data/out_stats.npy: [rough, AO, metal] x [mean, std, MAD]. Those nine span three orders of magnitude
in scale (means ~0.1..0.9, MADs ~0.02..0.3), so they are modelled in a transformed space:
means through a logit, stds and MADs through a log.

Selection is nested inside each held-out family: hyperparameters are chosen by an inner 5-fold over the
training materials only, so the reported numbers do not see the held-out family.
"""
import re
import sys

import numpy as np

sys.path.insert(0, ".")
from pbrnet import data as DT

rng_global = np.random.default_rng(0)
G = np.load("../data/gstats.npy").astype(np.float64)
O = np.load("../data/out_stats.npy").astype(np.float64)
sets = DT.load_sets()
N = len(G)

# ---------------------------------------------------------------- features
def build_features(g):
    cols = []
    for o in range(9):
        m = g[:, 3 * o: 3 * o + 3]
        s = g[:, 3 * o + 3: 3 * o + 6]
        luma = m.mean(1)
        mx, mn = m.max(1), m.min(1)
        sat = (mx - mn) / np.maximum(mx, 1e-6)
        spread = m.std(1)
        cols += [luma, s.mean(1), sat, spread]
        if o:
            pm = g[:, 3 * (o - 1): 3 * (o - 1) + 3].mean(1)
            ps = g[:, 3 * (o - 1) + 3: 3 * (o - 1) + 6].mean(1)
            cols += [luma / np.maximum(pm, 1e-6), s.mean(1) / np.maximum(ps, 1e-6)]
    X = np.stack(cols, 1)
    return X


X = build_features(G)
# drop constant columns, standardise later per fold
keep = X.std(0) > 1e-6
X = X[:, keep]
print(f"features {X.shape}   materials {N}")

# ---------------------------------------------------------------- targets
def fwd(y):
    out = np.empty_like(y)
    for c in range(9):
        col = y[:, c]
        if c % 3 == 0:  # means in [0,1]
            p = np.clip(col, 0.01, 0.99)
            out[:, c] = np.log(p / (1 - p))
        else:           # stds and MADs, positive
            out[:, c] = np.log(np.clip(col, 0.004, 2.0))
    return out


def inv(z):
    out = np.empty_like(z)
    for c in range(9):
        if c % 3 == 0:
            out[:, c] = 1 / (1 + np.exp(-z[:, c]))
        else:
            out[:, c] = np.exp(z[:, c])
    return out


Z = fwd(O)

LABELS = []
for kind, off in (("mean", 0), ("std", 3), ("mad", 6)):
    for ch in ("rough", "AO", "metal"):
        LABELS.append(f"{ch}_{kind}")

fam = lambda n: re.sub(r"\d.*$", "", n)  # noqa: E731
families = sorted(set(fam(e["set"]) for e in sets))
member = {f: np.array([i for i, e in enumerate(sets) if fam(e["set"]) == f]) for f in families}


# ---------------------------------------------------------------- models
def fit_ridge(Xtr, Ztr, lam):
    mu, sd = Xtr.mean(0), Xtr.std(0) + 1e-9
    A = (Xtr - mu) / sd
    A = np.concatenate([A, np.ones((len(A), 1))], 1)
    W = np.linalg.solve(A.T @ A + lam * np.eye(A.shape[1]), A.T @ Ztr)
    return (mu, sd, W)


def pred_ridge(model, Xte):
    mu, sd, W = model
    A = (Xte - mu) / sd
    A = np.concatenate([A, np.ones((len(A), 1))], 1)
    return A @ W


def fit_rrr(Xtr, Ztr, lam, rank):
    mu, sd, W = fit_ridge(Xtr, Ztr, lam)
    # reduced rank on the centred prediction: low-rank approximation of W[:-1]
    U, s, Vt = np.linalg.svd(W[:-1], full_matrices=False)
    r = min(rank, len(s))
    return (mu, sd, W, (U[:, :r] * s[:r]) @ Vt[:r])


def pred_rrr(model, Xte):
    mu, sd, W, Wr = model
    A = (Xte - mu) / sd
    return A @ Wr + W[-1]


def fit_pcaridge(Xtr, Ztr, lam, k):
    mu, sd = Xtr.mean(0), Xtr.std(0) + 1e-9
    A = (Xtr - mu) / sd
    U, s, Vt = np.linalg.svd(A, full_matrices=False)
    V = Vt[: min(k, len(s))].T
    P = A @ V
    W = np.linalg.solve(P.T @ P + lam * np.eye(P.shape[1]), P.T @ Ztr)
    return (mu, sd, V, W, Ztr.mean(0))


def pred_pcaridge(model, Xte):
    mu, sd, V, W, zb = model
    return (((Xte - mu) / sd) @ V) @ W + zb


def fit_krr(Xtr, Ztr, gamma, lam):
    mu, sd = Xtr.mean(0), Xtr.std(0) + 1e-9
    A = (Xtr - mu) / sd
    d2 = ((A[:, None, :] - A[None, :, :]) ** 2).sum(-1)
    K = np.exp(-gamma * d2)
    alpha = np.linalg.solve(K + lam * np.eye(len(K)), Ztr)
    return (mu, sd, A, gamma, alpha)


def pred_krr(model, Xte):
    mu, sd, A, gamma, alpha = model
    B = (Xte - mu) / sd
    d2 = ((B[:, None, :] - A[None, :, :]) ** 2).sum(-1)
    return np.exp(-gamma * d2) @ alpha


def fit_knn(Xtr, Ztr, k, gamma):
    mu, sd = Xtr.mean(0), Xtr.std(0) + 1e-9
    return (mu, sd, (Xtr - mu) / sd, Ztr, k, gamma)


def pred_knn(model, Xte):
    mu, sd, A, Ztr, k, gamma = model
    B = (Xte - mu) / sd
    d2 = ((B[:, None, :] - A[None, :, :]) ** 2).sum(-1)
    W = np.exp(-gamma * d2)
    idx = np.argsort(-W, axis=1)[:, :k]
    out = np.empty((len(B), Ztr.shape[1]))
    for i in range(len(B)):
        w = W[i, idx[i]]
        out[i] = (Ztr[idx[i]] * w[:, None]).sum(0) / max(w.sum(), 1e-9)
    return out


GRIDS = {
    "ridge": [(l,) for l in (0.1, 1.0, 10.0, 100.0, 1000.0)],
    "rrr": [(l, r) for l in (1.0, 10.0, 100.0) for r in (1, 2, 3, 4, 5, 6)],
    "pca": [(l, k) for l in (0.1, 1.0, 10.0) for k in (4, 8, 12, 20)],
    "krr": [(g, l) for g in (0.002, 0.005, 0.01, 0.02, 0.05) for l in (0.01, 0.1, 1.0)],
    "knn": [(k, g) for k in (3, 5, 9, 15, 25) for g in (0.005, 0.02, 0.05)],
}
FIT = {"ridge": fit_ridge, "rrr": fit_rrr, "pca": fit_pcaridge, "krr": fit_krr, "knn": fit_knn}
PRED = {"ridge": pred_ridge, "rrr": pred_rrr, "pca": pred_pcaridge, "krr": pred_krr, "knn": pred_knn}


def inner_select(name, Xtr, Ztr, seed=0):
    rs = np.random.default_rng(seed)
    idx = rs.permutation(len(Xtr))
    folds = np.array_split(idx, 5)
    best, best_hp = 1e18, None
    for hp in GRIDS[name]:
        err = 0.0
        for f in folds:
            itr = np.setdiff1d(idx, f)
            m = FIT[name](Xtr[itr], Ztr[itr], *hp)
            err += ((PRED[name](m, Xtr[f]) - Ztr[f]) ** 2).sum()
        if err < best:
            best, best_hp = err, hp
    return best_hp


def outer_cv(name):
    per_stat = np.zeros(9)
    base = np.zeros(9)
    n = np.zeros(9)
    for fold, f in enumerate(families):
        te = member[f]
        tr = np.setdiff1d(np.arange(N), te)
        hp = inner_select(name, X[tr], Z[tr], seed=fold)
        m = FIT[name](X[tr], Z[tr], *hp)
        p = PRED[name](m, X[te])
        per_stat += ((p - Z[te]) ** 2).sum(0)
        base += ((Z[tr].mean(0) - Z[te]) ** 2).sum(0)
        n += len(te)
    return per_stat / n, base / n


print(f"\nleave-one-family-out (130 families), nested hyperparameter selection")
print(f"{'model':8s}{'overall ratio':>15s}   per-statistic ratios")
results = {}
for name in ("ridge", "rrr", "pca", "krr", "knn"):
    mse, b = outer_cv(name)
    ratio = mse.sum() / b.sum()
    results[name] = (ratio, mse / b)
    rs = " ".join(f"{v:.2f}" for v in (mse / b))
    print(f"{name:8s}{ratio:15.3f}   {rs}")

best = min(results, key=lambda k: results[k][0])
print(f"\nbest family: {best}  overall ratio {results[best][0]:.3f}")
print("per statistic:")
for lab, r in zip(LABELS, results[best][1]):
    print(f"  {lab:12s} ratio {r:.3f}")
