"""Thumbnail contact sheet of candidate inputs, to choose a photographic selection."""
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from pbrnet import data as DT

OUT = DT.ROOT / "outputs" / "candidates_thumbnails.png"
CANDIDATES = [
    "AA3_cauldron", "AHM_Lantern_01_brass", "AHM_metal_trash_can", "AHM_pot_enamel_01",
    "AHM_planter_box_01", "AHT_rough_wood", "AHT_rocky_terrain", "AHT_coast_land_rocks_01",
    "AZ_planks", "AZ_wood floor 1", "AZ_stone wall 11", "AA_ring2",
    "AA2_kn2", "AM_BP1", "AA7_statue", "AHM_quiver_tree_02",
]


def font(size=18):
    try:
        return ImageFont.load_default(size=size)
    except Exception:
        return ImageFont.load_default()


def main():
    sets = {s["set"]: s for s in DT.load_sets()}
    tw, th, cols = 256, 256, 4
    rows = (len(CANDIDATES) + cols - 1) // cols
    sheet = Image.new("RGB", (cols * tw, rows * (th + 24)), (24, 24, 24))
    d = ImageDraw.Draw(sheet)
    for i, name in enumerate(CANDIDATES):
        alb, *_ = DT.load_arrays(sets[name])
        im = Image.fromarray(alb).convert("RGB").resize((tw, th), Image.LANCZOS)
        r, c = divmod(i, cols)
        x, y = c * tw, r * (th + 24)
        d.text((x + 4, y + 3), f"{name}  {alb.shape[1]}x{alb.shape[0]}", fill=(240, 240, 240), font=font())
        sheet.paste(im, (x, y + 22))
    sheet.save(OUT)
    print("wrote", OUT, sheet.size)


if __name__ == "__main__":
    main()
