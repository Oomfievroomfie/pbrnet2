"""Build a uint8 cache of every texture set: albedo / roughness / ao / metalness.

All maps of a set are resampled to the albedo's resolution.  Missing AO -> 255,
missing metalness -> 0, which is the baseline's documented handling of absent maps.
"""
import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image
import torch

ROOT = Path(__file__).resolve().parent.parent
INPUTS = ROOT / "inputs"
CACHE = ROOT / "data" / "cache"


def load_rgb(name):
    return np.asarray(Image.open(INPUTS / name).convert("RGB"), dtype=np.uint8)


def load_gray(name):
    return np.asarray(Image.open(INPUTS / name).convert("L"), dtype=np.uint8)


def resize_to(arr, hw, is_color):
    im = Image.fromarray(arr if is_color else arr)
    im = im.resize((hw[1], hw[0]), Image.BILINEAR)
    return np.asarray(im, dtype=np.uint8)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--catalogue", type=Path, default=ROOT / "data" / "inventory.json")
    args = parser.parse_args()
    CACHE.mkdir(parents=True, exist_ok=True)
    rows = json.loads(args.catalogue.read_text(encoding="utf-8"))
    kept = []
    for r in rows:
        if not (r["albedo"] and r["roughness"]):
            continue
        missing = [r[key][0] for key in ("albedo", "roughness", "ao", "metalness")
                   if r[key] and not (INPUTS / r[key][0]).is_file()]
        if missing:
            raise FileNotFoundError(f"{r['set']}: missing selected source maps {missing}")
        alb = load_rgb(r["albedo"][0])
        h, w = alb.shape[:2]
        rough = load_gray(r["roughness"][0])
        ao = load_gray(r["ao"][0]) if r["ao"] else None
        metal = load_gray(r["metalness"][0]) if r["metalness"] else None
        if rough.shape != (h, w):
            rough = resize_to(rough, (h, w), False)
        if ao is not None and ao.shape != (h, w):
            ao = resize_to(ao, (h, w), False)
        if metal is not None and metal.shape != (h, w):
            metal = resize_to(metal, (h, w), False)
        if ao is None:
            ao = np.full((h, w), 255, np.uint8)
        if metal is None:
            metal = np.zeros((h, w), np.uint8)

        entry = dict(r)
        entry.update(
            height=h,
            width=w,
            has_ao=bool(r["ao"]),
            has_metalness=bool(r["metalness"]),
            cache=str(Path("cache") / (r["set"].replace("#", "__") + ".npz")),
        )
        out = CACHE / (r["set"].replace("#", "__") + ".npz")
        # 64x64 whole-texture thumbnail (the global-view input, at the same scale the model
        # sees at inference); and the same thumbnail of the AO-baked albedo.
        TH = 64
        at = torch.from_numpy(alb.astype(np.float32) / 255.0).permute(2, 0, 1)[None]
        aot = torch.from_numpy(ao.astype(np.float32) / 255.0)[None, None]
        thumb = torch.nn.functional.adaptive_avg_pool2d(at, TH)
        baked = torch.nn.functional.adaptive_avg_pool2d(at * aot, TH)
        np.savez(
            out,
            albedo=alb,
            roughness=rough,
            ao=ao,
            metalness=metal,
            thumb=thumb[0].permute(1, 2, 0).numpy().astype(np.float16),
            thumb_baked=baked[0].permute(1, 2, 0).numpy().astype(np.float16),
        )
        kept.append(entry)
        if len(kept) % 50 == 0:
            print(f"cached {len(kept)}/{len(rows)} catalogue entries", flush=True)

    (ROOT / "data" / "sets.json").write_text(json.dumps(kept, indent=1))
    print(f"cached {len(kept)} sets")
    sizes = {}
    for e in kept:
        sizes[(e["height"], e["width"])] = sizes.get((e["height"], e["width"]), 0) + 1
    print("distinct sizes:", len(sizes))


if __name__ == "__main__":
    main()

