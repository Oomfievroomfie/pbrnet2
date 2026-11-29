"""What is actually in train / dev / holdout / qual, and does it cover the cauldron's category?

For every set: albedo mean colour, metalness mean, and an "object render" indicator -- the
fraction of 8x8 blocks whose albedo is almost constant, which is what an object photographed
or rendered on a smooth background looks like (a tiling material has none).
"""
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from pbrnet import data as DT

ROOT = Path(__file__).resolve().parent.parent
OUT = Path(__file__).resolve().parent


def stats():
    sets = DT.load_sets()
    splits = DT.make_splits()
    where = {}
    for name in ("train", "dev", "holdout", "qual"):
        for e in splits[name]:
            where[e["set"]] = name
    rows = []
    for e in sets:
        alb, rough, ao, metal = DT.load_arrays(e)
        a = torch.from_numpy(alb.astype(np.float32) / 255.0).permute(2, 0, 1)[None]
        g = a.mean(1)
        sq = F.avg_pool2d(g * g, 8)
        m8 = F.avg_pool2d(g, 8)
        std8 = (sq - m8 * m8).clamp_min(0).sqrt()
        flat = float((std8[0] < 0.02).float().mean())
        rows.append(
            dict(
                set=e["set"],
                split=where.get(e["set"], "?"),
                size=f"{e['width']}x{e['height']}",
                rgb=[round(float(v), 3) for v in a.mean((2, 3))[0].tolist()],
                metal=round(float(metal.astype(np.float32).mean() / 255), 3),
                has_metal=bool(e["has_metalness"]),
                flat=round(flat, 3),
            )
        )
    return rows


def main():
    rows = stats()
    (OUT / "coverage.json").write_text(json.dumps(rows, indent=1))
    for split in ("train", "dev", "holdout", "qual"):
        sub = [r for r in rows if r["split"] == split]
        obj = [r for r in sub if r["flat"] > 0.25]
        print(
            f"{split:8s} sets={len(sub):4d}  object-render-looking={len(obj):3d}  "
            f"with metalness map={sum(r['has_metal'] for r in sub):3d}  "
            f"object-render AND metalness={sum(1 for r in obj if r['has_metal']):3d}"
        )
    print()
    caul = next(r for r in rows if r["set"] == "AA3_cauldron")
    print("AA3_cauldron:", caul)
    # nearest training sets by mean albedo colour, restricted to object renders with a metalness map
    cands = [r for r in rows if r["split"] == "train" and r["flat"] > 0.25 and r["has_metal"]]
    c = np.array(caul["rgb"])
    cands.sort(key=lambda r: float(np.abs(np.array(r["rgb"]) - c).sum()))
    print(f"\ntraining sets that are object renders WITH a metalness map ({len(cands)}):")
    for r in cands:
        print("   ", r)
    print("\nall object-render training sets, by flatness:")
    for r in sorted([r for r in rows if r["split"] == "train" and r["flat"] > 0.25], key=lambda r: -r["flat"])[:40]:
        print("   ", r)


if __name__ == "__main__":
    main()

