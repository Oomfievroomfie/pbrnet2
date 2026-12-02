"""Rebuild one set's cache file, using build_cache's own loaders so the result is identical in kind.

A `BadZipFile: Bad CRC-32` from `DT.load_arrays` is a partially written `data/cache/<set>.npz`. Rebuilding
one file is cheaper than the whole cache build and cannot change any other set.

Usage: python work/rebuild_cache_one.py <set name> [<set name> ...]
"""
import json
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "work"))
import build_cache as BC  # noqa: E402

KEYS = ("albedo", "roughness", "ao", "metalness", "thumb", "thumb_baked")


def rebuild(target):
    rows = json.loads((ROOT / "data" / "inventory.json").read_text())
    hit = [r for r in rows if r["set"] == target]
    assert len(hit) == 1, f"{target}: {len(hit)} inventory entries"
    r = hit[0]
    alb = BC.load_rgb(r["albedo"][0])
    h, w = alb.shape[:2]
    rough = BC.load_gray(r["roughness"][0])
    ao = BC.load_gray(r["ao"][0]) if r["ao"] else None
    metal = BC.load_gray(r["metalness"][0]) if r["metalness"] else None
    if rough.shape != (h, w):
        rough = BC.resize_to(rough, (h, w), False)
    if ao is not None and ao.shape != (h, w):
        ao = BC.resize_to(ao, (h, w), False)
    if metal is not None and metal.shape != (h, w):
        metal = BC.resize_to(metal, (h, w), False)
    if ao is None:
        ao = np.full((h, w), 255, np.uint8)
    if metal is None:
        metal = np.zeros((h, w), np.uint8)
    th = 64
    at = torch.from_numpy(alb.astype(np.float32) / 255.0).permute(2, 0, 1)[None]
    aot = torch.from_numpy(ao.astype(np.float32) / 255.0)[None, None]
    thumb = torch.nn.functional.adaptive_avg_pool2d(at, th)
    baked = torch.nn.functional.adaptive_avg_pool2d(at * aot, th)
    out = ROOT / "data" / "cache" / (target.replace("#", "__") + ".npz")
    np.savez(out, albedo=alb, roughness=rough, ao=ao, metalness=metal,
             thumb=thumb[0].permute(1, 2, 0).numpy().astype(np.float16),
             thumb_baked=baked[0].permute(1, 2, 0).numpy().astype(np.float16))
    with np.load(out) as z:                       # read it back: the CRC is the thing that failed before
        shapes = {k: z[k].shape for k in KEYS}
        for k in KEYS:
            assert z[k].size > 0, k
    print(f"rebuilt {out.name}: {alb.shape[1]}x{alb.shape[0]}, {shapes}")


def main():
    targets = sys.argv[1:]
    if not targets:
        print(__doc__)
        return 1
    for t in targets:
        rebuild(t)
    return 0


if __name__ == "__main__":
    sys.exit(main())
