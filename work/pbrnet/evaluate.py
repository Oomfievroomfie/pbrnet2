"""Common evaluation: identical pixel sets and metrics for every candidate."""
from __future__ import annotations

import hashlib
import json
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from . import data as DT
from . import descriptor as D
from . import infer as INF

ROOT = Path(__file__).resolve().parent.parent.parent
CACHE = ROOT / "data" / "evaldesc"

SPECS = {
    # checkpoint selection: a spread of 24 sets, one crop per set, one fixed pixel sample per
    # crop.  Sample-level, not image-level: every set is in training.
    "mon": dict(which="all", nsets=24, crops=1, size=128, npx=2048, seed=11, stride=16),
    # reporting subsets: all 384 sets, one crop each, a different (disjoint) pixel sample
    "dev": dict(which="all", nsets=0, crops=1, size=192, npx=2048, seed=21),
    "hold": dict(which="all", nsets=0, crops=1, size=192, npx=2048, seed=31),
}


_POINTS_CACHE = {}


def points_for(spec_name, splits):
    """Memoised `_points`; called once per spec per process instead of once per model."""
    if spec_name not in _POINTS_CACHE:
        _POINTS_CACHE[spec_name] = _points(SPECS[spec_name], splits)
    return _POINTS_CACHE[spec_name]


def _points(spec, splits):
    pool = splits[spec["which"]]
    pool = pool[:: spec.get("stride", 1)]
    n = spec["nsets"] or len(pool)
    pool = pool[:n]
    out = []
    for k, e in enumerate(pool):
        alb, rough, ao, metal = DT.load_arrays(e)
        H, W = rough.shape
        tgt_map = np.stack([rough, ao, metal], -1).astype(np.float32) / 255.0
        rng = np.random.default_rng(spec["seed"] + k * 7919)
        for c in range(spec["crops"]):
            y0 = int(rng.integers(0, H))
            x0 = int(rng.integers(0, W))
            S = spec["size"]
            if spec["npx"]:
                iy = rng.integers(0, S, size=spec["npx"])
                ix = rng.integers(0, S, size=spec["npx"])
            else:
                gy, gx = np.mgrid[0:S, 0:S]
                iy, ix = gy.ravel(), gx.ravel()
            ys = (y0 + iy) % H
            xs = (x0 + ix) % W
            out.append(
                dict(
                    entry=e,
                    y0=y0,
                    x0=x0,
                    size=S,
                    iy=iy.astype(np.int64),
                    ix=ix.astype(np.int64),
                    ys=ys.astype(np.int64),
                    xs=xs.astype(np.int64),
                    tgt=tgt_map[ys, xs],
                )
            )
    return out


def _setstats(mode):
    """{set_name: 54-vector} for every set, computed once and cached (a few tens of kB)."""
    f = CACHE / f"setstats_{mode}.npz"
    CACHE.mkdir(parents=True, exist_ok=True)
    if f.exists():
        z = np.load(f)
        return {k: z[k] for k in z.files}
    tab = {}
    for e in DT.load_sets():
        alb, *_ = DT.load_arrays(e)
        img = torch.from_numpy(alb.astype(np.float32) / 255.0).permute(2, 0, 1)
        tab[e["set"]] = INF._stats(img, mode).numpy()
    np.savez(f, **tab)
    return tab


_THUMBS = {}


def _thumbs(size=8):
    """size -> {set: S*S*3 box-thumbnail values} for its albedo at native scale (plain, not AO-baked).

    The per-set summary the thumbnail models consume is a set of colour values, so at evaluation it is the
    thumbnail of the same image the points are sampled from - the scale-1, un-baked entry of
    `data/thumb<S>.npy`, which is the same function `infer._thumb` computes from an image.
    """
    if size not in _THUMBS:
        tab = np.load(DT.DATA / f"thumb{size}.npy")
        sets = DT.load_sets()
        _THUMBS[size] = {e["set"]: tab[i, 0, 0].reshape(-1).astype(np.float32)
                         for i, e in enumerate(sets)}
    return _THUMBS[size]


def _descriptors(points, mode, stats=False, colour=False, texture=False, hint=0.5, thumb=0):
    """Baseline inputs for a point set, cached on disk. `thumb` is the thumbnail edge size, 0 for none."""
    key = hashlib.sha1(
        json.dumps([[p["entry"]["set"], p["y0"], p["x0"], p["size"], len(p["ys"]), int(p["ys"].sum())] for p in points]).encode()
        + mode.encode() + f"thumb{thumb}".encode()
    ).hexdigest()[:16]
    CACHE.mkdir(parents=True, exist_ok=True)
    f = CACHE / f"{key}.npy"
    sf = CACHE / f"{key}_stats.npy"
    tf = CACHE / f"{key}_thumb.npy"
    def _assemble(arr672):
        out = np.asarray(arr672, dtype=np.float32)
        if colour:
            out = np.concatenate([out, D.colour_feats(torch.from_numpy(out)).numpy()], 1)
        if texture:
            out = np.concatenate([out, D.texture_feats(torch.from_numpy(out[:, :672])).numpy()], 1)
        if stats:
            out = np.concatenate([out, np.load(sf)], 1)
        if thumb:
            out = np.concatenate([out, np.load(tf)], 1)
        return out

    if f.exists() and (not stats or sf.exists()) and (not thumb or tf.exists()):
        return _assemble(np.load(f, mmap_mode="r"))
    # NOTE: `points` is one entry per crop (each carrying `npx` pixels), and
    # `_points` emits them grouped by set in increasing order, so concatenating per-set
    # chunks reproduces the point order exactly.
    chunks = []
    byset = {}
    for i, p in enumerate(points):
        byset.setdefault(p["entry"]["set"], []).append(i)
    for sname, idxs in byset.items():
        alb, *_ = DT.load_arrays(points[idxs[0]]["entry"])
        img = torch.from_numpy(alb.astype(np.float32) / 255.0).permute(2, 0, 1)
        H, W = img.shape[-2:]
        pyr = D.build_pyramid(D.extend_img(img[None], mode), mode)
        for i in idxs:
            p = points[i]
            chunks.append(
                D.sample_exact(
                    pyr,
                    torch.as_tensor(p["ys"]).long(),
                    torch.as_tensor(p["xs"]).long(),
                    H,
                    W,
                    mode,
                    torch.full((len(p["ys"]),), float(hint)),
                ).numpy()
            )
    arr = np.concatenate(chunks, 0).astype(np.float16)
    np.save(f, arr)
    if stats:
        tab = _setstats(mode)
        st = np.stack([tab[p["entry"]["set"]] for p in points for _ in range(len(p["ys"]))], 0).astype(np.float32)
        np.save(sf, st)
    if thumb:
        tab = _thumbs(thumb)
        th = np.stack([tab[p["entry"]["set"]] for p in points for _ in range(len(p["ys"]))], 0)
        np.save(tf, th.astype(np.float32))
    return _assemble(arr)


def with_stats_head(model, desc, pts):
    """Append the frozen stats head's nine per-set numbers to a descriptor matrix.

    One thumbnail per set -> nine predicted output statistics, reused for every sample of that set.
    """
    if not hasattr(model, "stats"):
        return desc
    thumbs = {e["set"]: DT.load_thumbs(e)[0] for e in DT.load_sets()}
    per_set = {}
    for p in pts:
        n = p["entry"]["set"]
        if n not in per_set:
            th = torch.from_numpy(thumbs[n]).permute(2, 0, 1)[None].float()
            th = torch.nn.functional.adaptive_avg_pool2d(th, 32)
            with torch.no_grad():
                per_set[n] = model.stats(th).numpy()[0]
    extra = np.stack([per_set[p["entry"]["set"]] for p in pts for _ in range(len(p["ys"]))], 0)
    return np.concatenate([np.asarray(desc, dtype=np.float32), extra], 1)


def _desc_key(points, mode, hint=0.5):
    return (
        hashlib.sha1(
            json.dumps(
                [[p["entry"]["set"], p["y0"], p["x0"], p["size"], len(p["ys"]), int(p["ys"].sum())] for p in points]
            ).encode()
            + mode.encode()
            + f"|{float(hint):.3f}".encode()
        ).hexdigest()[:16]
    )


def build_descriptor_cache(spec_names, splits, mode="circular", verbose=True, hint=0.5):
    """Fill the descriptor caches for several evaluation specs in ONE pass over the sets.

    Each set's octave pyramid costs ~39 ms (nine full-resolution levels), so building the
    `dev` and `hold` caches separately doubles the only expensive part of evaluation.  This
    builds every requested spec's cache from a single pyramid per set.
    """
    CACHE.mkdir(parents=True, exist_ok=True)
    todo = []
    for name in spec_names:
        pts = points_for(name, splits)
        f = CACHE / f"{_desc_key(pts, mode, hint)}.npy"
        if not f.exists():
            todo.append((name, pts, f))
    if not todo:
        if verbose:
            print("descriptor caches already present")
        return
    # set -> {spec index: [point indices]}
    sets = sorted({p["entry"]["set"] for _, pts, _ in todo for p in pts})
    by = {name: {} for name, _, _ in todo}
    for name, pts, _ in todo:
        for i, p in enumerate(pts):
            by[name].setdefault(p["entry"]["set"], []).append(i)
    out = {}
    for name, pts, f in todo:
        n = sum(len(p["ys"]) for p in pts)
        out[name] = np.zeros((n, D.DIM), np.float16)
    entries = {s["set"]: s for s in DT.load_sets()}
    t0 = time.perf_counter()
    for k, s in enumerate(sets):
        alb, *_ = DT.load_arrays(entries[s])
        img = torch.from_numpy(alb.astype(np.float32) / 255.0).permute(2, 0, 1)
        H, W = img.shape[-2:]
        pyr = D.build_pyramid(D.extend_img(img[None], mode), mode)
        for name, pts, _ in todo:
            for i in by[name].get(s, []):
                p = pts[i]
                out[name][i * len(p["ys"]) : (i + 1) * len(p["ys"])] = D.sample_exact(
                    pyr,
                    torch.as_tensor(p["ys"]).long(),
                    torch.as_tensor(p["xs"]).long(),
                    H,
                    W,
                    mode,
                    torch.full((len(p["ys"]),), float(hint)),
                ).numpy()
        if verbose and k % 64 == 0:
            print(f"  {k}/{len(sets)} sets  {time.perf_counter()-t0:.1f}s", flush=True)
    for name, pts, f in todo:
        np.save(f, out[name])
        if verbose:
            print(f"  wrote {f.name}  {out[name].shape}  {time.perf_counter()-t0:.1f}s", flush=True)


def evaluate(model, spec_name, splits, mode="circular", points=None, hint=0.5):
    spec = SPECS[spec_name] if isinstance(spec_name, str) else spec_name
    pts = points if points is not None else (points_for(spec_name, splits) if isinstance(spec_name, str) else _points(spec, splits))
    is_base = getattr(model, "descriptor_model", False)
    tgt = np.concatenate([p["tgt"] for p in pts], 0)
    preds = []
    if is_base:
        thumb_dim = int(getattr(model, "thumb_dim", 0))
        thumb_model = int(round((thumb_dim / 3) ** 0.5)) if thumb_dim else 0   # 0 = no summary block
        desc = _descriptors(pts, mode, getattr(model, "needs_stats", False) and not thumb_model,
                            getattr(model, "needs_colour", False),
                            getattr(model, "needs_texture", False), hint=hint, thumb=thumb_model)
        desc = with_stats_head(model, desc, pts)
        model.eval()
        outs = []
        with torch.no_grad():
            for s in range(0, len(desc), 8192):
                x = torch.from_numpy(np.asarray(desc[s : s + 8192], dtype=np.float32))
                outs.append(model.predict(x).numpy())
        preds = np.concatenate(outs, 0)
    else:
        model.eval()
        cur = None
        buf = []
        with torch.no_grad():
            for p in pts:
                if cur is None or p["entry"]["set"] != cur["set"]:
                    cur = p["entry"]
                    alb, *_ = DT.load_arrays(cur)
                    img = torch.from_numpy(alb.astype(np.float32) / 255.0).permute(2, 0, 1)
                    INF.set_global(model, img)
                y = INF.predict_region(model, img, p["y0"], p["x0"], p["size"], mode)
                buf.append(y[:, p["iy"], p["ix"]].numpy().T)
        preds = np.concatenate(buf, 0)
    preds = np.clip(preds, 0.0, 1.0)
    err = preds - tgt
    mae = np.abs(err).mean(0)
    mse = (err**2).mean(0)
    # per-set breakdown (macro average) so a single unusual texture cannot dominate
    per: dict[str, list] = {}
    i = 0
    for p in pts:
        k = len(p["tgt"])
        per.setdefault(p["entry"]["set"], []).append((i, i + k))
        i += k
    per_set = {}
    for name, spans in per.items():
        e = np.concatenate([err[a:b] for a, b in spans], 0)
        per_set[name] = {
            "mae": np.abs(e).mean(0).tolist(),
            "mse": (e**2).mean(0).tolist(),
        }
    macro_mae = np.mean([v["mae"] for v in per_set.values()], 0)
    macro_mse = np.mean([v["mse"] for v in per_set.values()], 0)
    return {
        "n": int(len(tgt)),
        "mae": mae.tolist(),
        "mse": mse.tolist(),
        "mae_all": float(mae.mean()),
        "mse_all": float(mse.mean()),
        "macro_mae": macro_mae.tolist(),
        "macro_mse": macro_mse.tolist(),
        "macro_mae_all": float(macro_mae.mean()),
        "macro_mse_all": float(macro_mse.mean()),
        "per_set": per_set,
    }




