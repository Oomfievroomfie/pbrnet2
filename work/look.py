"""Large side-by-side of GT vs every model, one map, whole image. For looking, not measuring."""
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

MODELS = ["baseline", "descrnet", "descrglobal", "msunet", "pyrconv", "dilated"]


def font(size=22):
    try:
        return ImageFont.load_default(size=size)
    except Exception:
        return ImageFont.load_default()


def to_u8(a):
    return (np.clip(a, 0.0, 1.0) * 255.0 + 0.5).astype(np.uint8)


def tile(arr, name, tw):
    im = Image.fromarray(to_u8(arr), "L").convert("RGB").resize((tw, tw), Image.LANCZOS)
    d = ImageDraw.Draw(im)
    d.rectangle([0, 0, im.width, 26], fill=(0, 0, 0))
    d.text((5, 3), name, fill=(255, 255, 255), font=font())
    return im


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--prefix", default="")
    ap.add_argument("--channel", type=int, default=2, help="0 rough, 1 AO, 2 metalness")
    ap.add_argument("--tile", type=int, default=512)
    ap.add_argument("--textures", nargs="+", required=True)
    ap.add_argument("--models", nargs="*", default=MODELS)
    ap.add_argument("--diff", action="store_true", help="render |pred - GT| x3 instead of pred")
    a = ap.parse_args()
    torch.set_num_threads(6)
    OUT.mkdir(parents=True, exist_ok=True)
    names = ["roughness", "AO", "metalness"]
    colors = [(255, 210, 120), (140, 220, 140), (255, 130, 130)]

    models = {n: RUN.load_run((a.prefix + n) if a.prefix else n)[0] for n in a.models}
    sets = {s["set"]: s for s in DT.load_sets()}
    for tex in a.textures:
        e = sets[tex]
        alb, rough, ao, metal = DT.load_arrays(e)
        img = torch.from_numpy(alb.astype(np.float32) / 255.0).permute(2, 0, 1)
        gt = np.stack([rough, ao, metal], -1).astype(np.float32) / 255.0
        tiles = [tile(gt[..., a.channel], f"GT {names[a.channel]}", a.tile)]
        for n in a.models:
            y = INF.full_map(models[n], img, mode="circular").permute(1, 2, 0).numpy()
            if a.diff:
                tiles.append(tile(np.abs(y[..., a.channel] - gt[..., a.channel]) * 3.0, f"|{n} - GT| x3", a.tile))
            else:
                tiles.append(tile(y[..., a.channel], n, a.tile))
        cols = min(4, len(tiles))
        rows = (len(tiles) + cols - 1) // cols
        sheet = Image.new("RGB", (cols * a.tile, rows * a.tile), (25, 25, 25))
        for i, t in enumerate(tiles):
            r, c = divmod(i, cols)
            sheet.paste(t, (c * a.tile, r * a.tile))
        stem = tex.replace("#", "_").replace(" ", "_")
        suffix = ("_" + "-".join(a.models)) + ("_diff" if a.diff else "")
        p = OUT / f"{stem}_{names[a.channel]}{suffix}.png"
        sheet.save(p)
        print("wrote", p, sheet.size)


if __name__ == "__main__":
    main()
