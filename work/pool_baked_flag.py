"""Recover the pool's AO-baked flag by replaying its RNG, and verify the replay against the pool itself.

build_pool.py chose each slot from the AO-baked albedo with `rng.random(n) < 0.5` but never recorded the
result, so half of every batch carries a fingerprint of the wrong image. The draw order is deterministic
(per set: for each of the three scales, `integers(H)`, `integers(W)`, `random(n) < 0.5`, with the same
`default_rng(7)`), so the flags can be recovered without rebuilding anything.

Verification, not faith: for a sample of rows, recompute the descriptor from the plain and from the baked
pyramid at that row's own (set, scale, y, x) and check that the pool row matches the one the replay says
it came from.

Usage: python work/pool_baked_flag.py [--verify N]
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "work"))
from build_pool import COUNT, OUT, down  # noqa: E402
from pbrnet import data as DT  # noqa: E402
from pbrnet import descriptor as D  # noqa: E402


def replay():
    sets = DT.load_sets()
    rng = np.random.default_rng(7)
    total = len(sets) * sum(COUNT.values())
    baked = np.zeros(total, dtype=np.uint8)
    pos = 0
    for si, e in enumerate(sets):
        alb_u8, rough_u8, ao_u8, metal_u8 = DT.load_arrays(e)
        for s in (1, 2, 4):
            H, W = down(alb_u8, s).shape[:2]
            n = COUNT[s]
            y = rng.integers(0, H, size=n)
            x = rng.integers(0, W, size=n)
            baked[pos : pos + n] = (rng.random(n) < 0.5).astype(np.uint8)
            pos += n
    assert pos == total, (pos, total)
    return sets, baked


def verify(sets, baked, k, seed=0):
    """Recompute k pool rows from the plain and the baked pyramid and see which the flag predicts."""
    rng = np.random.default_rng(seed)
    desc = np.load(OUT / "desc.npy", mmap_mode="r")
    meta = {m["set"]: m for m in json.loads((OUT / "meta.json").read_text())}
    ok = 0
    for j in rng.choice(len(baked), size=k, replace=False):
        # which set and which scale block does row j belong to
        si = 0
        for i, e in enumerate(sets):
            m = meta[e["set"]]
            if m["start"] <= j < m["start"] + m["count"]:
                si, m0 = i, m
                break
        off = j - m0["start"]
        s = 1 if off < COUNT[1] else (2 if off < COUNT[1] + COUNT[2] else 4)
        k0 = off - (0 if s == 1 else COUNT[1] if s == 2 else COUNT[1] + COUNT[2])
        # the coordinates were drawn before the flag; re-draw them by replaying up to this row
        rng2 = np.random.default_rng(7)
        y = x = None
        for i in range(si + 1):
            alb_u8, rough_u8, ao_u8, metal_u8 = DT.load_arrays(sets[i])
            for ss in (1, 2, 4):
                H, W = down(alb_u8, ss).shape[:2]
                n = COUNT[ss]
                yy = rng2.integers(0, H, size=n)
                xx = rng2.integers(0, W, size=n)
                fl = rng2.random(n) < 0.5
                if i == si and ss == s:
                    y, x, flag = int(yy[k0]), int(xx[k0]), bool(fl[k0])

        alb = down(alb_u8.astype(np.float32) / 255.0, s)
        mp = down(np.stack([rough_u8, ao_u8, metal_u8], -1).astype(np.float32) / 255.0, s)
        H, W = alb.shape[:2]
        hint = D.metal_hint(metal_u8)
        h = torch.tensor([hint if hint is not None else 0.5])
        outs = []
        for arr in (alb, alb * mp[..., 1:2]):
            pyr = D.build_pyramid(D.extend_img(torch.from_numpy(arr).permute(2, 0, 1)[None], "circular"),
                                  "circular")
            outs.append(D.sample_exact(pyr, torch.tensor([y]), torch.tensor([x]), H, W, "circular", h)[0].numpy())
        row = np.asarray(desc[j], dtype=np.float32)
        e_plain = float(np.abs(outs[0] - row).max())
        e_baked = float(np.abs(outs[1] - row).max())
        good = (e_baked < e_plain) == flag
        ok += int(good and min(e_plain, e_baked) < 5e-3)
        print(f"  row {j:6d} {sets[si]['set'][:22]:22s} scale 1/{s} y={y:4d} x={x:4d} "
              f"flag {int(flag)}  err plain {e_plain:.4f} baked {e_baked:.4f}  "
              f"{'ok' if good else 'MISMATCH'}")
    print(f"verify: {ok}/{k} rows agree with the replay and are near-exact")
    return ok


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--verify", type=int, default=8)
    a = ap.parse_args()
    sets, baked = replay()
    print(f"replayed flags: {baked.shape[0]} rows, {baked.mean():.3f} baked "
          f"({int(baked.sum())} of {len(baked)})")
    ok = verify(sets, baked, a.verify)
    if ok < a.verify:
        print("FAIL: replay does not reproduce the pool; do not use these flags")
        return 1
    np.save(OUT / "baked.npy", baked)
    print(f"wrote {OUT / 'baked.npy'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
