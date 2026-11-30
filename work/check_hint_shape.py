"""Why did the hint image report two different sizes? Print what PIL actually sees."""
from pathlib import Path

from PIL import Image

BASE = Path(__file__).resolve().parent.parent / "copyrighted_nocommit" / "test_yesmetal"
for stem in ["TX_A_Steel_gauntlet", "TX_W_Saber_blade", "Tx_A_ice minions_shield2"]:
    for p in sorted(BASE.iterdir()):
        if p.stem == stem or p.name.startswith(stem + "_XX_metalhint"):
            im = Image.open(p)
            print(f"{p.name}: mode {im.mode} size {im.size} frames {getattr(im, 'n_frames', 1)} "
                  f"info {list(im.info)}")
            im2 = im.convert("L")
            print(f"    after convert('L'): {im2.mode} {im2.size}")
            im3 = im.convert("RGBA")
            print(f"    after convert('RGBA'): {im3.mode} {im3.size}")
