"""Look at the new out-of-input samples: albedo next to its metalness hint, at 1:1 (nearest upscaled).

Nothing here is training data. These are hand-painted game textures, a different distribution from the
ambientCG scans, so the first thing is to see what the operator means by "the outputs are supposed to
look like this".
"""
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parent.parent
BASE = ROOT / "copyrighted_nocommit"
OUT = ROOT / "look" / "newtest"
OUT.mkdir(parents=True, exist_ok=True)


def font(size=14):
    try:
        return ImageFont.load_default(size=size)
    except Exception:
        return ImageFont.load_default()


def to_rgb(im):
    if im.mode in ("RGBA", "LA", "P"):
        im = im.convert("RGBA")
        bg = Image.new("RGBA", im.size, (40, 40, 40, 255))
        return Image.alpha_composite(bg, im).convert("RGB")
    return im.convert("RGB")


def label(img, text, pad=4, height=20):
    strip = Image.new("RGB", (img.width, height), (18, 18, 18))
    ImageDraw.Draw(strip).text((pad, 3), text, fill=(240, 240, 240), font=font(13))
    out = Image.new("RGB", (img.width, img.height + height), (18, 18, 18))
    out.paste(strip, (0, 0))
    out.paste(img, (0, height))
    return out


def pairs(folder, tile):
    d = BASE / folder
    files = sorted(p for p in d.iterdir() if p.is_file())
    albedos = [p for p in files if "_XX_metalhint" not in p.name]
    rows = []
    for p in albedos:
        alb = Image.open(p)
        rgb = to_rgb(alb)
        hint = None
        for q in files:
            if q.name.startswith(p.stem + "_XX_metalhint"):
                hint = Image.open(q)
        w, h = rgb.size
        scale = tile / max(w, h)
        tw, th = max(1, round(w * scale)), max(1, round(h * scale))
        a = rgb.resize((tw, th), Image.NEAREST)
        tiles = [label(a, f"{p.name} {w}x{h}")]
        if hint is not None:
            hm = np.asarray(hint.convert("L"))
            hm_img = Image.fromarray(hm, "L").convert("RGB")
            hw, hh = hint.size
            note = "HINT " + ("(transposed)" if (hw, hh) == (h, w) and w != h else "")
            tiles.append(label(hm_img.resize((tw, th), Image.NEAREST), note))
        rows.append(tiles)
    # one sheet per folder, rows = images, columns = albedo, hint
    ncol = max(len(r) for r in rows)
    cw = max(t.width for r in rows for t in r)
    ch = max(t.height for r in rows for t in r)
    sheet = Image.new("RGB", (ncol * cw, len(rows) * ch), (12, 12, 12))
    for y, r in enumerate(rows):
        for x, t in enumerate(r):
            sheet.paste(t, (x * cw, y * ch))
    path = OUT / f"inputs_{folder}.png"
    sheet.save(path)
    print(f"wrote {path}  ({sheet.width}x{sheet.height})")
    return path


if __name__ == "__main__":
    pairs("test_yesmetal", 256)
    pairs("test_nometal", 128)
