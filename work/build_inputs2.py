"""Build a second data root, data_plus/, that is data/ plus the hand-curated sets in inputs2/.

Everything the 384 existing sets contribute is copied byte for byte, so a training run on data_plus differs
from one on data/ only by the appended rows. Appended, not rebuilt: the first 672 000 pool rows, the first
384 statistics rows and the first 384 set indices are identical in both roots.

The 8 new sets carry Color and Roughness only (5 also have AO, none has Metalness), so their metalness is
0.0 by the documented "absent map" handling - they are non-metal inputs with no map, exactly like the 282
existing sets in that position.

Writes: data_plus/sets.json, data_plus/cache/*.npz, data_plus/baseline_pool/*,
        data_plus/gstats*.npy, data_plus/set_weight.json
"""
import json
import shutil
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "work"))
from build_stats import stats_from_image  # noqa: E402
from build_stats_baked import stats_of_baked  # noqa: E402
from build_stats_scales import stats_at  # noqa: E402
from pbrnet import data as DT  # noqa: E402
from pbrnet import descriptor as D  # noqa: E402

SRC = ROOT / "data"
DST = ROOT / "data_plus"
IN2 = ROOT / "inputs2"
COUNT = {1: 1000, 2: 500, 4: 250}
SUFFIX = {"_Color": "albedo", "_Roughness": "roughness", "_AmbientOcclusion": "ao",
          "_Metalness": "metalness"}


def scan_inputs2():
    groups = {}
    for p in sorted(IN2.iterdir()):
        if not p.is_file():
            continue
        for suf, key in SUFFIX.items():
            if p.stem.endswith(suf):
                name = p.stem[: -len(suf)]
                groups.setdefault(name, {})[key] = p
                break
    out = []
    for name, m in sorted(groups.items()):
        if "albedo" not in m or "roughness" not in m:
            print(f"  skipping {name}: albedo={('albedo' in m)} roughness={('roughness' in m)}")
            continue
        out.append((name, m))
    return out


def cache_one(name, m):
    """Same encoding as build_cache.py: RGB albedo, maps resampled to it, absent -> 255 / 0."""
    from PIL import Image
    alb = np.asarray(Image.open(m["albedo"]).convert("RGB"), dtype=np.uint8)
    h, w = alb.shape[:2]
    def g(key, fill):
        if key not in m:
            return np.full((h, w), fill, np.uint8)
        a = np.asarray(Image.open(m[key]).convert("L"), dtype=np.uint8)
        if a.shape != (h, w):
            a = np.asarray(Image.fromarray(a).resize((w, h), Image.BILINEAR), dtype=np.uint8)
        return a
    rough = g("roughness", 128)
    ao = g("ao", 255)
    metal = g("metalness", 0)
    TH = 64
    at = torch.from_numpy(alb.astype(np.float32) / 255.0).permute(2, 0, 1)[None]
    aot = torch.from_numpy(ao.astype(np.float32) / 255.0)[None, None]
    thumb = torch.nn.functional.adaptive_avg_pool2d(at, TH)
    baked = torch.nn.functional.adaptive_avg_pool2d(at * aot, TH)
    (DST / "cache").mkdir(parents=True, exist_ok=True)
    key = name.replace("#", "__")
    np.savez(DST / "cache" / f"{key}.npz", albedo=alb, roughness=rough, ao=ao, metalness=metal,
             thumb=thumb[0].permute(1, 2, 0).numpy().astype(np.float16),
             thumb_baked=baked[0].permute(1, 2, 0).numpy().astype(np.float16))
    return dict(set=name, albedo=[m["albedo"].name], roughness=[m["roughness"].name],
                ao=[m["ao"].name] if "ao" in m else [],
                metalness=[m["metalness"].name] if "metalness" in m else [],
                aug_albedo=[], material=name, height=h, width=w, has_ao=("ao" in m),
                has_metalness=("metalness" in m), cache=str(Path("cache") / f"{key}.npz"))


def down(a, s):
    if s == 1:
        return a
    t = torch.from_numpy(a).permute(2, 0, 1)[None].float()
    return torch.nn.functional.avg_pool2d(t, s)[0].permute(1, 2, 0).numpy()


def load_new(e):
    """The new sets live in data_plus/cache, which DT.load_arrays would not find (it reads data/)."""
    z = np.load(DST / e["cache"])
    return z["albedo"], z["roughness"], z["ao"], z["metalness"]


def pool_rows(e, rng):
    """build_pool.py's per-set body, verbatim in behaviour."""
    alb_u8, rough_u8, ao_u8, metal_u8 = load_new(e)
    hint = D.metal_hint(metal_u8)
    maps = np.stack([rough_u8, ao_u8, metal_u8], -1).astype(np.float32) / 255.0
    rows = []
    for s in (1, 2, 4):
        alb = down(alb_u8.astype(np.float32) / 255.0, s)
        mp = down(maps, s)
        H, W = alb.shape[:2]
        baked = alb * mp[..., 1:2]
        pyr_a = D.build_pyramid(D.extend_img(torch.from_numpy(alb).permute(2, 0, 1)[None], "circular"),
                                "circular")
        pyr_b = D.build_pyramid(D.extend_img(torch.from_numpy(baked).permute(2, 0, 1)[None], "circular"),
                                "circular")
        n = COUNT[s]
        ys = torch.from_numpy(rng.integers(0, H, size=n)).long()
        xs = torch.from_numpy(rng.integers(0, W, size=n)).long()
        use_baked = rng.random(n) < 0.5
        h = torch.full((n,), hint if hint is not None else 0.5)
        d_a = D.sample_exact(pyr_a, ys, xs, H, W, "circular", h)
        d_b = D.sample_exact(pyr_b, ys, xs, H, W, "circular", h)
        m = torch.from_numpy(use_baked)[:, None]
        d = torch.where(m, d_b, d_a)
        t = torch.from_numpy(mp[ys.numpy(), xs.numpy()])
        mt = torch.from_numpy(mp[..., 2])[None, None]
        sm = []
        for k in (4, 8):
            bl = torch.nn.functional.avg_pool2d(
                torch.nn.functional.pad(mt, (k // 2,) * 4, mode="replicate"), k, 1)[0, 0]
            sm.append(bl[ys, xs])
        rows.append((d.numpy().astype(np.float16), t.numpy().astype(np.float16),
                     torch.stack(sm, 1).numpy().astype(np.float16), use_baked.astype(np.uint8)))
    return (np.concatenate([r[0] for r in rows], 0), np.concatenate([r[1] for r in rows], 0),
            np.concatenate([r[2] for r in rows], 0), np.concatenate([r[3] for r in rows], 0), hint)


def main():
    pairs = scan_inputs2()
    print(f"inputs2: {len(pairs)} sets with albedo+roughness")
    DST.mkdir(parents=True, exist_ok=True)
    base_sets = json.loads((SRC / "sets.json").read_text())
    new_sets = []
    for name, m in pairs:
        e = cache_one(name, m)
        new_sets.append(e)
        print(f"  {name}: {e['width']}x{e['height']} ao={e['has_ao']} metal={e['has_metalness']}")

    # ---- pool: copy the existing arrays and append
    (DST / "baseline_pool").mkdir(parents=True, exist_ok=True)
    kw = {}
    for f in ("desc", "tgt", "set", "metal_smooth", "baked"):
        a = np.load(SRC / "baseline_pool" / f"{f}.npy", mmap_mode="r")
        kw[f] = a
    old = {k: np.asarray(v) for k, v in kw.items()}
    meta = json.loads((SRC / "baseline_pool" / "meta.json").read_text())
    nold = len(old["desc"])
    per = 1000 + 500 + 250
    total = nold + per * len(new_sets)
    desc = np.empty((total, 672), np.float16)
    tgt = np.empty((total, 3), np.float16)
    sid = np.empty((total,), np.int32)
    ms = np.empty((total, 2), np.float16)
    bk = np.empty((total,), np.uint8)
    desc[:nold], tgt[:nold], sid[:nold], ms[:nold], bk[:nold] = (
        old["desc"], old["tgt"], old["set"], old["metal_smooth"], old["baked"])
    rng = np.random.default_rng(7)
    pos = nold
    for k, (e, (name, _m)) in enumerate(zip(new_sets, pairs)):
        d, t, sm, ub, hint = pool_rows(e, rng)
        n = len(d)
        desc[pos:pos + n], tgt[pos:pos + n] = d, t
        sid[pos:pos + n], ms[pos:pos + n], bk[pos:pos + n] = len(base_sets) + k, sm, ub
        meta.append({"set": name, "start": pos, "count": n, "hint": hint})
        pos += n
    for f, a in (("desc", desc), ("tgt", tgt), ("set", sid), ("metal_smooth", ms), ("baked", bk)):
        np.save(DST / "baseline_pool" / f"{f}.npy", a)
    (DST / "baseline_pool" / "meta.json").write_text(json.dumps(meta))
    print(f"pool: {nold} -> {total} rows, {len(meta)} sets")

    # ---- statistics tables: copy, append
    g = np.load(SRC / "gstats.npy")
    gs = np.load(SRC / "gstats_scales.npy")
    gb = np.load(SRC / "gstats_baked_scales.npy")
    add_g = np.zeros((len(new_sets), 54), np.float32)
    add_gs = np.zeros((len(new_sets), 3, 54), np.float32)
    add_gb = np.zeros((len(new_sets), 3, 54), np.float32)
    for k, e in enumerate(new_sets):
        alb, rough, ao, metal = load_new(e)
        add_g[k] = stats_from_image(
            torch.from_numpy(alb.astype(np.float32) / 255.0).permute(2, 0, 1)[None]).numpy()
        for j, s in enumerate((1, 2, 4)):
            add_gs[k, j] = stats_at(alb, s)
            add_gb[k, j] = stats_of_baked(alb, ao, s)
    np.save(DST / "gstats.npy", np.concatenate([g, add_g], 0))
    np.save(DST / "gstats_scales.npy", np.concatenate([gs, add_gs], 0))
    np.save(DST / "gstats_baked_scales.npy", np.concatenate([gb, add_gb], 0))
    print(f"stats: gstats {g.shape} -> {(len(g) + len(new_sets), 54)}")

    (DST / "sets.json").write_text(json.dumps(base_sets + new_sets, indent=1))
    w = json.loads((SRC / "set_weight.json").read_text())
    for name, _ in pairs:
        w.setdefault(name, 1.0)
    (DST / "set_weight.json").write_text(json.dumps(w, indent=1))
    print(f"wrote {DST} with {len(base_sets) + len(new_sets)} sets")


if __name__ == "__main__":
    main()
