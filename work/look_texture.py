"""Render one texture from inputs/ through a checkpoint and report what its background actually is.

The page is fed arbitrary images, so this path takes the file directly rather than going through the
catalogue: the point is to see what a model does to a texture it was never given.
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "work"))
from pbrnet import infer as INF, runs as RUN  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("image", help="path to the albedo image")
    ap.add_argument("tags", nargs="+", help="run tags, optional @checkpoint")
    ap.add_argument("--hint", type=float, default=0.5)
    ap.add_argument("--crop", default=None, help="y0,x0,size for the 1:1 crop")
    ap.add_argument("--out", default="look")
    a = ap.parse_args()

    im = Image.open(a.image).convert("RGB")
    alb = np.asarray(im, dtype=np.uint8)
    h, w = alb.shape[:2]
    img = torch.from_numpy(alb).permute(2, 0, 1).float().div_(255)
    print(f"{Path(a.image).name}: {w}x{h}")
    lum = alb.astype(np.float32).mean(2)
    dark = lum < 16
    print(f"  pixels with mean value < 16/255: {dark.sum()} ({100 * dark.mean():.2f} %)")
    if dark.any():
        vals = alb[dark]
        print(f"  their per-channel min/median/max: {vals.min()} {int(np.median(vals))} {vals.max()}")
        print(f"  how many are exactly 0 in all channels: {int((vals.max(1) == 0).sum())}")
        print(f"  how many are non-zero in every channel but <= 16: {int(((vals.min(1) > 0) & (vals.max(1) <= 16)).sum())}")

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    if a.crop:
        y0, x0, s = (int(v) for v in a.crop.split(","))
    else:
        y0, x0, s = h // 4, w // 4, min(160, min(h, w) // 2)
    tiles = [np.repeat(alb[y0:y0 + s, x0:x0 + s].mean(2).astype(np.uint8), 2, 0).repeat(2, 1)]
    names = ["albedo"]
    for label in a.tags:
        tag, _, which = label.partition("@")
        model, cfg = RUN.load_run(tag, which or "best")
        model.eval()
        with torch.no_grad():
            y = INF.full_map(model, img, mode="circular", hint=a.hint).numpy()
        for ci, cname in enumerate(("rough", "ao", "metal")):
            plane = np.clip(y[ci], 0, 1)
            u8 = (plane * 255).round().astype(np.uint8)
            Image.fromarray(u8).save(out / f"suit_{cname}_{tag}.png")
            crop = u8[y0:y0 + s, x0:x0 + s]
            tiles.append(np.repeat(np.repeat(crop, 2, 0), 2, 1))
            names.append(f"{tag} {cname}")
            if cname == "rough":
                print(f"  {tag} roughness: mean {plane.mean():.4f}  min {plane.min():.4f}  max {plane.max():.4f}")
                # what the model says in the dark background vs at the plate
                if dark.any():
                    print(f"    in the dark region: mean {plane[dark].mean():.4f}  "
                          f"p05 {np.percentile(plane[dark], 5):.4f}  p95 {np.percentile(plane[dark], 95):.4f}"
                          f"  spread {plane[dark].std():.4f}")
                print(f"    elsewhere:          mean {plane[~dark].mean():.4f}  spread {plane[~dark].std():.4f}")
    sheet = np.concatenate(tiles, 1) if len(tiles) > 1 else tiles[0]
    Image.fromarray(sheet).save(out / "suit_crops.png")
    print(f"  wrote {out / 'suit_crops.png'}  ({' | '.join(names)}, 1:1 crop at {y0},{x0} {s}x{s} at 2x)")


if __name__ == "__main__":
    main()
