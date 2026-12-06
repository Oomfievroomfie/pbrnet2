"""Side by side: albedo | GT | block U-Net | descriptor model | 4x error for each.

    work\\.venv\\Scripts\\python.exe work/compare_block.py block_valid25m th8_ship Wood060#1K

Renders one montage per set to runs/compare_<set>.png and prints per-channel MAE.
"""
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "work"))
from pbrnet import data as DT, infer as INF, runs as RUN  # noqa: E402


def to_img(a):
    return (np.clip(a, 0, 1) * 255 + 0.5).astype(np.uint8)


def main():
    tag_a, tag_b = sys.argv[1], sys.argv[2]
    names = sys.argv[3:] or ["Wood060#1K", "DiamondPlate009#1K"]
    size = 256
    sets = {e["set"]: e for e in DT.load_sets()}
    ma, _ = RUN.load_run(tag_a)
    mb, _ = RUN.load_run(tag_b)
    ma.eval()
    mb.eval()
    for name in names:
        e = sets[name]
        alb, rough, ao, metal = DT.load_arrays(e)
        H, W = rough.shape
        S = min(size, H, W)
        y0, x0 = (H - S) // 2, (W - S) // 2
        img = torch.from_numpy(alb[y0:y0 + S, x0:x0 + S].astype(np.float32) / 255).permute(2, 0, 1)
        gt = np.stack([rough[y0:y0 + S, x0:x0 + S], ao[y0:y0 + S, x0:x0 + S],
                       metal[y0:y0 + S, x0:x0 + S]]).astype(np.float32) / 255
        with torch.no_grad():
            pa = INF.full_map(ma, img, mode="circular", tile=0).numpy()
            pb = INF.full_map(mb, img, mode="circular", tile=0).numpy()
        panels = [to_img(img.permute(1, 2, 0).numpy()), to_img(gt.transpose(1, 2, 0))]
        for p, t in ((pa, tag_a), (pb, tag_b)):
            panels += [to_img(p.transpose(1, 2, 0)), to_img(np.abs(p - gt).transpose(1, 2, 0) * 4.0)]
            print(f"  {name:22s} {t:16s} MAE r/a/m "
                  f"{np.abs(p[0]-gt[0]).mean():.4f} {np.abs(p[1]-gt[1]).mean():.4f} "
                  f"{np.abs(p[2]-gt[2]).mean():.4f}  within-image std "
                  f"{[round(float(p[i].std()), 4) for i in range(3)]} "
                  f"(target {[round(float(gt[i].std()), 4) for i in range(3)]})")
        sep = np.full((S, 6, 3), 128, np.uint8)
        row = panels[0]
        for p in panels[1:]:
            row = np.concatenate([row, sep, p], 1)
        out = ROOT / "runs" / f"compare_{name.replace('#', '_')}.png"
        Image.fromarray(row).save(out)
        print("wrote", out)
        print("  order: albedo | GT(r,a,m) | block pred | block 4x err | descriptor pred | descriptor 4x err")


if __name__ == "__main__":
    main()
