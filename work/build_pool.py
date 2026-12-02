"""Precompute the baseline's fixed (descriptor, target) pool.

Mirrors the documented dataset: 1000 random pixels at native resolution, 500 at half and
250 at quarter resolution per texture set.  The 50 % AO-baked-albedo substitution of the
baseline's recipe is baked into the pool (each slot is drawn with p=0.5 from an
AO-baked-albedo copy), so a pool entry is a faithful draw from its training distribution.
"""
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from pbrnet import descriptor as D  # noqa: E402
from pbrnet import data as DT  # noqa: E402

COUNT = {1: 1000, 2: 500, 4: 250}
OUT = Path(__file__).resolve().parent.parent / "data" / "baseline_pool"


def down(a, s):
    if s == 1:
        return a
    t = torch.from_numpy(a).permute(2, 0, 1)[None].float()
    t = torch.nn.functional.avg_pool2d(t, s)
    return t[0].permute(1, 2, 0).numpy()


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    sets = DT.load_sets()
    total = len(sets) * (1000 + 500 + 250)
    desc = np.lib.format.open_memmap(OUT / "desc.npy", mode="w+", dtype=np.float16, shape=(total, D.DIM))
    tgt = np.lib.format.open_memmap(OUT / "tgt.npy", mode="w+", dtype=np.float16, shape=(total, 3))
    sid = np.lib.format.open_memmap(OUT / "set.npy", mode="w+", dtype=np.int32, shape=(total,))
    baked_rows = np.lib.format.open_memmap(OUT / "baked.npy", mode="w+", dtype=np.uint8, shape=(total,))
    ms = np.lib.format.open_memmap(OUT / "metal_smooth.npy", mode="w+", dtype=np.float16, shape=(total, 2))
    meta = []
    rng = np.random.default_rng(7)
    pos = 0
    t0 = time.perf_counter()
    for si, e in enumerate(sets):
        alb_u8, rough_u8, ao_u8, metal_u8 = DT.load_arrays(e)
        hint = D.metal_hint(metal_u8)
        maps = np.stack([rough_u8, ao_u8, metal_u8], -1).astype(np.float32) / 255.0
        rows = []
        bake_flags = []
        for s in (1, 2, 4):
            alb = down(alb_u8.astype(np.float32) / 255.0, s)
            mp = down(maps, s)
            H, W = alb.shape[:2]
            baked = alb * mp[..., 1:2]
            ta = torch.from_numpy(alb).permute(2, 0, 1)[None]
            tb = torch.from_numpy(baked).permute(2, 0, 1)[None]
            pyr_a = D.build_pyramid(D.extend_img(ta, "circular"), "circular")
            pyr_b = D.build_pyramid(D.extend_img(tb, "circular"), "circular")
            n = COUNT[s]
            ys = torch.from_numpy(rng.integers(0, H, size=n)).long()
            xs = torch.from_numpy(rng.integers(0, W, size=n)).long()
            use_baked = rng.random(n) < 0.5
            bake_flags.append(use_baked)
            h = torch.full((n,), hint if hint is not None else 0.5)
            d_a = D.sample_exact(pyr_a, ys, xs, H, W, "circular", h)
            d_b = D.sample_exact(pyr_b, ys, xs, H, W, "circular", h)
            m = torch.from_numpy(use_baked)[:, None]
            d = torch.where(m, d_b, d_a)
            t = torch.from_numpy(mp[ys.numpy(), xs.numpy()])
            # metalness averaged over 4x4 and 8x8 boxes centred on the pixel
            mt = torch.from_numpy(mp[..., 2])[None, None]
            sm = []
            for k in (4, 8):
                bl = torch.nn.functional.avg_pool2d(
                    torch.nn.functional.pad(mt, (k // 2,) * 4, mode="replicate"), k, 1
                )[0, 0]
                sm.append(bl[ys, xs])
            rows.append((d.numpy().astype(np.float16), t.numpy().astype(np.float16),
                         torch.stack(sm, 1).numpy().astype(np.float16)))
        d = np.concatenate([r[0] for r in rows], 0)
        t = np.concatenate([r[1] for r in rows], 0)
        sm = np.concatenate([r[2] for r in rows], 0)
        k = len(d)
        desc[pos : pos + k] = d
        tgt[pos : pos + k] = t
        sid[pos : pos + k] = si
        baked_rows[pos : pos + k] = np.concatenate(bake_flags)
        ms[pos : pos + k] = sm
        pos += k
        meta.append({"set": e["set"], "start": pos - k, "count": k, "hint": hint})
        if si % 40 == 0:
            print(f"{si}/{len(sets)} {time.perf_counter()-t0:.0f}s", flush=True)
    desc.flush()
    tgt.flush()
    sid.flush()
    baked_rows.flush()
    ms.flush()
    (OUT / "meta.json").write_text(json.dumps(meta))
    print("done", total, f"{time.perf_counter()-t0:.0f}s")


if __name__ == "__main__":
    main()

