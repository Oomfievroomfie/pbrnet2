"""Explicit-tag comparison sheet: GT plus any set of runs, one map, whole image."""
import argparse
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont

from pbrnet import data as DT
from pbrnet import infer as INF
from pbrnet import runs as RUN

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "look"
NAMES = ["roughness", "AO", "metalness"]


def font(size=22):
    try:
        return ImageFont.load_default(size=size)
    except Exception:
        return ImageFont.load_default()


def to_u8(a):
    return (np.clip(a, 0.0, 1.0) * 255.0 + 0.5).astype(np.uint8)


def pane(arr, name, tw, diff=False):
    im = Image.fromarray(to_u8(arr), "L").convert("RGB").resize((tw, tw), Image.LANCZOS)
    d = ImageDraw.Draw(im)
    d.rectangle([0, 0, im.width, 26], fill=(0, 0, 0))
    d.text((5, 3), name, fill=(255, 255, 255), font=font())
    return im


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tags", nargs="+", required=True, help="run tags in display order")
    ap.add_argument("--textures", nargs="+", required=True)
    ap.add_argument("--channel", type=int, default=2)
    ap.add_argument("--tile", type=int, default=512)
    a = ap.parse_args()
    torch.set_num_threads(6)
    OUT.mkdir(parents=True, exist_ok=True)
    models = [(t, RUN.load_run(t)[0]) for t in a.tags]
    sets = {s["set"]: s for s in DT.load_sets()}
    for tex in a.textures:
        e = sets[tex]
        alb, rough, ao, metal = DT.load_arrays(e)
        img = torch.from_numpy(alb.astype(np.float32) / 255.0).permute(2, 0, 1)
        gt = np.stack([rough, ao, metal], -1).astype(np.float32) / 255.0
        tiles = [pane(gt[..., a.channel], f"GT {NAMES[a.channel]}", a.tile)]
        for t, m in models:
            y = INF.full_map(m, img, mode="circular").permute(1, 2, 0).numpy()
            tiles.append(pane(y[..., a.channel], t, a.tile))
        cols = len(tiles)
        sheet = Image.new("RGB", (cols * a.tile, a.tile), (25, 25, 25))
        for i, t in enumerate(tiles):
            sheet.paste(t, (i * a.tile, 0))
        stem = tex.replace("#", "_").replace(" ", "_")
        p = OUT / f"{stem}_{NAMES[a.channel]}_cmp.png"
        sheet.save(p)
        print("wrote", p, sheet.size)


if __name__ == "__main__":
    main()
