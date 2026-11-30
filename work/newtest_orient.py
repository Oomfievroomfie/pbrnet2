"""The two non-square hint files are saved with the axes swapped relative to their albedo.

Check which of transpose / rotate90 / rotate-90 lines the mask up with the metal in the albedo, by
looking, before trusting any number computed against it.
"""
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parent.parent
BASE = ROOT / "copyrighted_nocommit" / "test_yesmetal"
OUT = ROOT / "look" / "newtest"
OUT.mkdir(parents=True, exist_ok=True)

TARGETS = ["TX_A_Steel_gauntlet", "TX_W_Saber_blade"]


def font(size=13):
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


def label(img, text):
    strip = Image.new("RGB", (img.width, 18), (18, 18, 18))
    ImageDraw.Draw(strip).text((4, 2), text, fill=(240, 240, 240), font=font())
    out = Image.new("RGB", (img.width, img.height + 18), (18, 18, 18))
    out.paste(strip, (0, 0))
    out.paste(img, (0, 18))
    return out


rows = []
for name in TARGETS:
    alb = to_rgb(Image.open(BASE / f"{name}.bmp" if (BASE / f"{name}.bmp").exists() else
                           BASE / f"{name}.BMP" if (BASE / f"{name}.BMP").exists() else
                           BASE / f"{name}.png"))
    hpath = [p for p in BASE.iterdir() if p.name.startswith(name + "_XX_metalhint")][0]
    hint = Image.open(hpath).convert("L")
    w, h = alb.size
    a = alb.resize((w, h), Image.NEAREST)
    print(f"{name}: albedo {alb.size}, hint {hint.size}")
    tiles = [label(a, f"{name} albedo {w}x{h}")]
    for lab, im in [("as-is", hint), ("transpose", hint.transpose(Image.TRANSPOSE)),
                    ("rot90", hint.transpose(Image.ROTATE_90)),
                    ("rot-90", hint.transpose(Image.ROTATE_270))]:
        if im.size != (w, h):
            tiles.append(label(Image.new("RGB", (w, h), (60, 0, 0)), f"{lab} {im.size} != {w}x{h}"))
            continue
        tiles.append(label(im.convert("RGB").resize((w, h), Image.NEAREST), f"{lab} {im.size}"))
    rows.append(tiles)

# lay out at 4x zoom so the shapes are readable
zoom = 3
cw = max(t.width for r in rows for t in r) * zoom
ch = max(t.height for r in rows for t in r) * zoom
sheet = Image.new("RGB", (5 * cw, len(rows) * ch), (12, 12, 12))
for y, r in enumerate(rows):
    for x, t in enumerate(r):
        sheet.paste(t.resize((t.width * zoom, t.height * zoom), Image.NEAREST), (x * cw, y * ch))
path = OUT / "orientation.png"
sheet.save(path)
print("wrote", path, sheet.size)
