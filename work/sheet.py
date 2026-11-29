"""Labeled thumbnail sheets so the categories can be identified by eye."""
import argparse
import math
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

from pbrnet import data as DT

OUT = Path(__file__).resolve().parent.parent / "outputs" / "sheets"


def font(size=14):
    try:
        return ImageFont.load_default(size=size)
    except Exception:
        return ImageFont.load_default()


def sheet(names, path, tile=180, cols=5):
    sets = {s["set"]: s for s in DT.load_sets()}
    rows = math.ceil(len(names) / cols)
    pad, lab = 2, 18
    W = cols * (tile + pad)
    H = rows * (tile + lab + pad)
    im = Image.new("RGB", (W, H), (20, 20, 20))
    d = ImageDraw.Draw(im)
    for i, n in enumerate(names):
        alb, *_ = DT.load_arrays(sets[n])
        t = Image.fromarray(alb).convert("RGB").resize((tile, tile), Image.LANCZOS)
        r, c = divmod(i, cols)
        x, y = c * (tile + pad), r * (tile + lab + pad)
        d.text((x + 2, y + 2), n[:30], fill=(240, 240, 240), font=font())
        im.paste(t, (x, y + lab))
    im.save(path)
    print("wrote", path, im.size, f"{len(names)} tiles")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--prefix", default=None, help="filter set names by prefix")
    ap.add_argument("--metal-only", action="store_true")
    ap.add_argument("--chunk", type=int, default=40, help="tiles per sheet")
    ap.add_argument("--start", type=int, default=0)
    ap.add_argument("--tag", default="sheet")
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    rows = DT.__dict__  # noqa
    sets = DT.load_sets()
    splits = DT.make_splits()
    train = {e["set"] for e in splits["train"]}
    names = [
        e["set"]
        for e in sets
        if e["set"] in train and (a.prefix is None or e["set"].startswith(a.prefix)) and (not a.metal_only or e["has_metalness"])
    ]
    names.sort()
    print(f"{len(names)} matching training sets")
    for k in range(a.start, len(names), a.chunk):
        part = names[k : k + a.chunk]
        sheet(part, OUT / f"{a.tag}_{k//a.chunk:02d}.png")


if __name__ == "__main__":
    main()
