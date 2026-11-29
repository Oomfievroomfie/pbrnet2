"""Is "bright means metal" actually supported by the labels?

If the materials that carry metal are systematically brighter or less saturated than the ones that do
not, then the model's brightness rule is Bayes-correct on this dataset and no input normalisation will
remove it. Measure per material: mean albedo luma, mean saturation, mean metalness.
"""
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image, ImageDraw, ImageFont
from pathlib import Path

from pbrnet import data as DT

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "look"


def font(size=20):
    try:
        return ImageFont.load_default(size=size)
    except Exception:
        return ImageFont.load_default()


def main():
    sets = DT.load_sets()
    rows = []
    for e in sets:
        alb, rough, ao, metal = DT.load_arrays(e)
        a = alb.astype(np.float32) / 255.0
        luma = (a * np.array([0.2126, 0.7152, 0.0722], dtype=np.float32)).sum(-1)
        sat = a.max(-1) - a.min(-1)
        m = metal.astype(np.float32) / 255.0
        rows.append(dict(set=e["set"], luma=float(luma.mean()), sat=float(sat.mean()),
                         metal=float(m.mean()), metal_area=float((m > 0.5).mean())))
    has = [r for r in rows if r["metal"] > 0.01]
    no = [r for r in rows if r["metal"] <= 0.01]
    print(f"materials with metal: {len(has)}   without: {len(no)}")
    for name, grp in (("metal-bearing", has), ("no metal", no)):
        L = np.array([r["luma"] for r in grp]); S = np.array([r["sat"] for r in grp])
        M = np.array([r["metal"] for r in grp])
        print(f"  {name:14s} luma mean {L.mean():.3f}  sat mean {S.mean():.3f}")
        if name == "metal-bearing":
            print(f"    within them: corr(metal fraction, luma) {np.corrcoef(M, L)[0,1]:+.3f}"
                  f"   corr(metal fraction, sat) {np.corrcoef(M, S)[0,1]:+.3f}")
    M = np.array([1.0 if r["metal"] > 0.01 else 0.0 for r in rows])
    L = np.array([r["luma"] for r in rows]); S = np.array([r["sat"] for r in rows])
    print(f"  over all {len(rows)}: corr(has metal, luma) {np.corrcoef(M, L)[0,1]:+.3f}"
          f"   corr(has metal, sat) {np.corrcoef(M, S)[0,1]:+.3f}")
    # pixel level: metal pixels vs non-metal pixels
    lp, sp, mp = [], [], []
    for e in sets:
        alb, _, _, metal = DT.load_arrays(e)
        a = alb.astype(np.float32) / 255.0
        luma = (a * np.array([0.2126, 0.7152, 0.0722], dtype=np.float32)).sum(-1).ravel()
        sat = (a.max(-1) - a.min(-1)).ravel()
        m = (metal.astype(np.float32) / 255.0).ravel()
        lp.append(luma); sp.append(sat); mp.append(m)
    luma = np.concatenate(lp); sat = np.concatenate(sp); m = np.concatenate(mp)
    hi, lo = m > 0.5, m < 0.05
    print(f"  PIXEL level: metal px n={hi.sum():,} luma {luma[hi].mean():.3f} sat {sat[hi].mean():.3f}")
    print(f"               non-metal px n={lo.sum():,} luma {luma[lo].mean():.3f} sat {sat[lo].mean():.3f}")

    # albedo sheet: the worst false-metal offenders next to real metal materials
    picks = ["AF_fur", "Snow012#1K", "AHM_kite_shield_body", "Bricks047#1K",
             "AM_BP5", "AHM_Lantern_01_brass", "MetalPlates013#1K", "AA3_cauldron"]
    by = {e["set"]: e for e in sets}
    tiles = []
    for name in picks:
        alb, _, _, metal = DT.load_arrays(by[name])
        im = Image.fromarray(alb).convert("RGB").resize((384, 384), Image.LANCZOS)
        d = ImageDraw.Draw(im)
        d.rectangle([0, 0, 384, 24], fill=(0, 0, 0))
        tag = "NO METAL" if name in picks[:4] else "METAL"
        d.text((4, 3), f"{tag}  {name}", fill=(255, 255, 255), font=font())
        tiles.append(im)
    sheet = Image.new("RGB", (len(tiles) * 384, 384), (25, 25, 25))
    for i, t in enumerate(tiles):
        sheet.paste(t, (i * 384, 0))
    p = OUT / "albedo_metal_vs_not.png"
    sheet.save(p)
    print("wrote", p, sheet.size)


if __name__ == "__main__":
    main()
