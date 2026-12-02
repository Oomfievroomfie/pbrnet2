"""Fit the frozen nine-statistics prior to whole-image thumbnails.

The target order is mean, standard deviation, then mean absolute deviation, each in
roughness/AO/metalness order. Cross-validation recomputes normalisation from each fold's
training families and compares raw-unit MAE with its training-median baseline.

Use --grouped to fit exclusively on the CPU trainer's training partition.
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "work"))
from pbrnet import data as DT  # noqa: E402
from pbrnet.material_split import families, split_materials  # noqa: E402
from thumb_augment import apply_photo, picks  # noqa: E402

HID = (32, 16)
EPOCHS = 1500


def targets(sets=None):
    """Nine per-set output statistics: means, stds, MADs of rough / AO / metal."""
    out = []
    if sets is None:
        sets = DT.load_sets()
    for e in sets:
        _, rough, ao, metal = DT.load_arrays(e)
        t = np.stack([rough, ao, metal], 0).astype(np.float32) / 255.0
        flat = t.reshape(3, -1)
        m = flat.mean(1)
        out.append(np.concatenate([m, flat.std(1), np.abs(flat - m[:, None]).mean(1)]))
    return np.stack(out)


def to_model_space(Y):
    """means -> logit, stds/MADs -> log, then standardise; returns (targets, tmu, tsd)."""
    means = np.clip(Y[:, :3], 1e-4, 1 - 1e-4)
    mean_t = np.log(means / (1 - means))
    rest_t = np.log(np.clip(Y[:, 3:], 1e-4, None))
    T = np.concatenate([mean_t, rest_t], 1)
    tmu, tsd = T.mean(0), np.maximum(T.std(0), 1e-6)
    return T, tmu, tsd


def fit_mlp(Xn, Tn, seed=0, epochs=EPOCHS, weight_decay=1e-3):
    torch.manual_seed(seed)
    net = torch.nn.Sequential(
        torch.nn.Linear(Xn.shape[1], HID[0]), torch.nn.Tanh(),
        torch.nn.Linear(HID[0], HID[1]), torch.nn.Tanh(),
        torch.nn.Linear(HID[1], 9))
    opt = torch.optim.Adam(net.parameters(), lr=3e-3, weight_decay=weight_decay)
    xb = torch.from_numpy(Xn).float()
    yb = torch.from_numpy(Tn).float()
    for _ in range(epochs):
        opt.zero_grad()
        ((net(xb) - yb) ** 2).mean().backward()
        opt.step()
    return net


def decode(z):
    """Decode the statistics in the same ranges as the inference head."""
    means = 1.0 / (1.0 + np.exp(-np.clip(z[:, :3], -80, 80)))
    spread = np.exp(np.clip(z[:, 3:], np.log(1e-4), np.log(0.5)))
    return np.concatenate([means, spread], 1)


def predict(net, Xn, tmu, tsd):
    with torch.no_grad():
        z = net(torch.from_numpy(Xn).float()).numpy() * tsd + tmu
    return decode(z)


def pack_head(net, mu, sd, tmu, tsd):
    """Fold the target scaling into the last layer for the inference equation."""
    arrays = {"mu": mu, "sd": sd, "zmu": tmu}
    for i, layer in enumerate(net[::2]):
        arrays[f"w{i}"] = layer.weight.detach().numpy()
        arrays[f"b{i}"] = layer.bias.detach().numpy()
    arrays["w2"] = arrays["w2"] * tsd[:, None]
    arrays["b2"] = arrays["b2"] * tsd
    return arrays


def augment_thumb(X, rng, tint_p=0.5, dc=0.0, dc_p=0.5):
    """Apply the thumbnail trainer's photometric draw."""
    _, tint, gain, gmask, gam, _, amix, dcoff = picks(len(X), rng, range(1), tint_p, 0, True,
                                                     dc=dc, dc_p=dc_p)
    return apply_photo(X.reshape(len(X), -1, 3), tint, gain, gmask, gam, amix, dcoff).reshape(X.shape)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--thumb", default="data/thumb8.npy")
    ap.add_argument("--folds", type=int, default=5, help="grouped cross-validation folds, or 0 to skip")
    ap.add_argument("--save-folds", action="store_true", help="save out-of-fold priors for pixel training")
    ap.add_argument("--aug", type=int, default=8, help="draws per (set, scale, bake)")
    ap.add_argument("--dc", type=float, default=0.0, help="max DC offset in 1/255 units")
    ap.add_argument("--dc_p", type=float, default=0.5)
    ap.add_argument("--out", default="data/stathead_thumb8.npz")
    ap.add_argument("--grouped", action="store_true", help="fit only the training side of the family split")
    ap.add_argument("--split-seed", type=int, default=0)
    ap.add_argument("--epochs", type=int, default=EPOCHS)
    ap.add_argument("--weight-decay", type=float, default=1e-3)
    ap.add_argument("--threads", type=int, default=4)
    a = ap.parse_args()
    if min(a.aug, a.epochs, a.threads) < 1 or a.folds < 0 or a.folds == 1 or a.weight_decay < 0:
        ap.error("use positive augmentation, epoch and thread counts, nonnegative decay, and 0 or at least 2 folds")
    if a.save_folds and not a.folds:
        ap.error("--save-folds requires cross-validation")
    torch.set_num_threads(a.threads)

    table = np.load(ROOT / a.thumb).astype(np.float32)
    sets = DT.load_sets()
    if table.ndim != 6 or table.shape[:3] != (len(sets), 3, 2) or table.shape[-1] != 3:
        raise ValueError(f"invalid thumbnail table shape {table.shape} for {len(sets)} sets")
    groups = families(sets) if a.grouped or a.folds else None
    fit_sets = split_materials(sets, groups, a.split_seed)["train"] if a.grouped else sets
    fit_names = {entry["set"] for entry in fit_sets}
    table = table[[entry["set"] in fit_names for entry in sets]]
    nvar = table.shape[1] * table.shape[2]
    clean = table.reshape(len(table) * nvar, -1)
    labels = np.repeat(targets(fit_sets), nvar, axis=0)
    rng = np.random.default_rng(1234)
    X = np.concatenate([clean] + [augment_thumb(clean, rng, dc=a.dc / 255.0, dc_p=a.dc_p)
                                  for _ in range(a.aug - 1)])
    Y = np.tile(labels, (a.aug, 1))
    row_set = np.tile(np.repeat(np.arange(len(fit_sets)), nvar), a.aug)
    print(f"fitting on {len(fit_sets)}/{len(sets)} sets, {len(X)} thumbnail rows", flush=True)

    def fit(x, y):
        mu, sd = x.mean(0), np.maximum(x.std(0), 1e-6)
        z, tmu, tsd = to_model_space(y)
        net = fit_mlp((x - mu) / sd, (z - tmu) / tsd, epochs=a.epochs,
                      weight_decay=a.weight_decay)
        return net, mu, sd, tmu, tsd

    net, mu, sd, tmu, tsd = fit(X, Y)
    arrays = pack_head(net, mu, sd, tmu, tsd)
    Xn = (X - mu) / sd
    print(f"  in-sample MAE by statistic: {np.abs(predict(net, Xn, tmu, tsd) - Y).mean(0)}", flush=True)

    if a.folds:
        family_per_set = np.array([groups[e["set"]] for e in fit_sets])
        unique = np.unique(family_per_set)
        if a.folds > len(unique):
            ap.error("there are fewer material families than folds")
        np.random.default_rng(0).shuffle(unique)
        errors, null_errors = [], []
        fold_ids = np.empty(len(fit_sets), dtype=np.int32)
        for fold, held in enumerate(np.array_split(unique, a.folds), 1):
            held_sets = np.isin(family_per_set, held)
            test = held_sets[row_set]
            xtr, ytr = X[~test], Y[~test]
            nf, mf, sf, tf, df = fit(xtr, ytr)
            if a.save_folds:
                fold_ids[held_sets] = fold - 1
                arrays.update({f"fold{fold-1}_{k}": v for k, v in pack_head(nf, mf, sf, tf, df).items()})
            pred = predict(nf, (X[test] - mf) / sf, tf, df)
            errors.append(np.abs(pred - Y[test]))
            null_errors.append(np.abs(np.median(ytr, axis=0) - Y[test]))
            print(f"  completed fold {fold}/{a.folds}", flush=True)
        mae = np.concatenate(errors).mean(0)
        null_mae = np.concatenate(null_errors).mean(0)
        print(f"  grouped CV MAE by statistic: {mae}")
        print(f"  ratio to fold training median: {mae / np.maximum(null_mae, 1e-9)}")
        if a.save_folds:
            arrays["fold_ids"] = fold_ids

    np.savez(ROOT / a.out, **arrays, fit_sets=[e["set"] for e in fit_sets])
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
