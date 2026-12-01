"""Contact sheets of the training catalogue, one per provenance group, albedo + the maps it carries.

Read-only: builds sheets in look/ (sheet data stays inside the repository because inputs/ is the supplied
dataset, not the copyrighted test set).
"""
import json
import re
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "look"
OUT.mkdir(exist_ok=True)
sets = json.loads((ROOT / "data" / "sets.json").read_text())
CACHE = ROOT / "data"


def group(e):
    n = e["set"]
    if re.search(r"#[0-9]+K$", n):
        return "ambientcg"
    if n.startswith(("AA", "AHM", "AHT", "AF_")):
        return "hand_a"
    return "hand_b"


def arr(e):
    z = np.load(CACHE / e["cache"])
    return z["albedo"], z["roughness"], z["ao"], z["metalness"], z["thumb"]


def font(s=11):
    try:
        return ImageFont.load_default(size=s)
    except Exception:
        return ImageFont.load_default()


def sheet(entries, path, cols=8, cell=96, rows_cap=None):
    rows = (len(entries) + cols - 1) // cols
    if rows_cap:
        rows = min(rows, rows_cap)
    pad, top = 4, 14
    W = cols * (cell * 4 + pad) + pad
    H = rows * (cell + top) + pad
    im = Image.new("RGB", (W, H), (12, 12, 12))
    d = ImageDraw.Draw(im)
    for i, e in enumerate(entries[: rows * cols]):
        r, c = divmod(i, cols)
        alb, rough, ao, met, thumb = arr(e)
        x0 = pad + c * (cell * 4 + pad)
        y0 = pad + r * (cell + top)
        tiles = [Image.fromarray(alb).resize((cell, cell), Image.BILINEAR),
                 Image.fromarray(rough).resize((cell, cell), Image.BILINEAR),
                 Image.fromarray(ao).resize((cell, cell), Image.BILINEAR),
                 Image.fromarray(met).resize((cell, cell), Image.BILINEAR)]
        for j, t in enumerate(tiles):
            im.paste(t, (x0 + j * cell, y0 + top))
        d.text((x0 + 1, y0 + 1), f"{e['set'][:16]} m{int(e['has_metalness'])} a{int(e['has_ao'])}",
               fill=(230, 230, 230), font=font())
    im.save(path)
    print(f"wrote {path}  ({im.width}x{im.height}, {len(entries)} sets shown)")


for g in ("ambientcg", "hand_a", "hand_b"):
    es = [e for e in sets if group(e) == g]
    sheet(es, OUT / f"data_{g}.png")
# and the metalness-carrying hand-assembled sets on their own: albedo | metalness only, bigger
es = [e for e in sets if group(e) != "ambientcg" and e["has_metalness"]]
rows = 8
im = Image.new("RGB", (8 * (2 * 120 + 6) + 6, rows * 132 + 6), (12, 12, 12))
d = ImageDraw.Draw(im)
for i, e in enumerate(es[: rows * 8]):
    r, c = divmod(i, 8)
    alb, _, _, met, _ = arr(e)
    x0, y0 = 6 + c * 246, 6 + r * 132
    im.paste(Image.fromarray(alb).resize((120, 120), Image.BILINEAR), (x0, y0 + 12))
    im.paste(Image.fromarray(met).resize((120, 120), Image.BILINEAR), (x0 + 126, y0 + 12))
    d.text((x0, y0), e["set"][:20], fill=(230, 230, 230), font=font())
im.save(OUT / "data_hand_metal.png")
print(f"wrote {OUT / 'data_hand_metal.png'} ({len(es)} hand-assembled sets with a metalness map)")
