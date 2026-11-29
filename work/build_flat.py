"""Consolidate every texture set into two flat memmaps so a random crop is one small read.

The npz-per-set cache keeps decompression out of the way but the training sampler draws from all
384 sets, so a per-set file cache thrashes.  These flat files are indexed directly.
"""
import json
from pathlib import Path

import numpy as np

from pbrnet import data as DT

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "data" / "flat"


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    sets = DT.load_sets()
    n_alb = sum(e["height"] * e["width"] * 3 for e in sets)
    n_tgt = n_alb
    print(f"{len(sets)} sets, {n_alb/1e6:.0f} MB albedo + {n_tgt/1e6:.0f} MB targets")
    alb = np.lib.format.open_memmap(OUT / "albedo.npy", mode="w+", dtype=np.uint8, shape=(n_alb,))
    tgt = np.lib.format.open_memmap(OUT / "targets.npy", mode="w+", dtype=np.uint8, shape=(n_tgt,))
    thumbs = np.zeros((len(sets), 64, 64, 3), np.float16)
    thumbs_b = np.zeros((len(sets), 64, 64, 3), np.float16)
    index = {}
    ao = to = 0
    for i, e in enumerate(sets):
        a, r, g, m = DT.load_arrays(e)
        t = np.stack([r, g, m], -1)
        n = a.size
        alb[ao : ao + n] = a.reshape(-1)
        tgt[to : to + n] = t.reshape(-1)
        index[e["set"]] = dict(idx=i, off=ao, h=int(e["height"]), w=int(e["width"]))
        ao += n
        to += n
        th, thb = DT.load_thumbs(e)
        thumbs[i] = th.astype(np.float16)
        thumbs_b[i] = thb.astype(np.float16)
        if i % 64 == 0:
            print(i, flush=True)
    alb.flush()
    tgt.flush()
    np.save(OUT / "thumbs.npy", thumbs)
    np.save(OUT / "thumbs_baked.npy", thumbs_b)
    (OUT / "index.json").write_text(json.dumps(index, indent=0))
    print("wrote", OUT)


if __name__ == "__main__":
    main()
