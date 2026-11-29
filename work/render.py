"""Render predictions from every candidate on a selection of input textures.

For each texture the model is run on the *whole* image (native domain handling, wrapping) and a
centre crop is written out.  One folder, one contact sheet per input.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont

from pbrnet import data as DT
from pbrnet import infer as INF
from pbrnet import runs as RUN

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "outputs"

RUNS = [
    ("baseline", "r4_baseline"),
    ("descrnet", "r4_descrnet"),
    ("descrglobal", "r6_descrglobal"),
    ("msunet", "r5_msunet_sm"),
    ("pyrconv", "r5_pyrconv_sm"),
    ("dilated", "r4_dilated"),
]

TEXTURES = [
    "AA3_cauldron",            # brass / copper vessel        (512x512, AO + metalness)
    "AHM_metal_trash_can",     # galvanised steel drum        (1024, metalness)
    "AA_ring2",                # dark metal + gemstone        (688x567, metalness)
    "AHT_rough_wood",          # weathered timber             (1024, AO)
    "AZ_wood floor 1",         # interior wood floor          (480, AO)
    "AHT_rocky_terrain",       # moss over brick / stone      (1024, AO)
]

CHANNELS = ["roughness", "AO", "metalness"]


def font(size=20):
    try:
        return ImageFont.load_default(size=size)
    except Exception:
        return ImageFont.load_default()


def to_u8(a):
    return (np.clip(a, 0.0, 1.0) * 255.0 + 0.5).astype(np.uint8)


def label(img, text, pad=4):
    f = font(20)
    strip = Image.new("RGB", (img.width, 26), (24, 24, 24))
    ImageDraw.Draw(strip).text((pad, 3), text, fill=(235, 235, 235), font=f)
    out = Image.new("RGB", (img.width, img.height + strip.height), (24, 24, 24))
    out.paste(strip, (0, 0))
    out.paste(img, (0, strip.height))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--crop", type=int, default=512)
    ap.add_argument("--tile", type=int, default=512)
    ap.add_argument("--textures", nargs="*", default=TEXTURES)
    ap.add_argument("--prefix", default="", help="run tag prefix, e.g. r7_")
    ap.add_argument("--outdir", default=None)
    a = ap.parse_args()
    torch.set_num_threads(6)
    outdir = Path(a.outdir) if a.outdir else OUT
    outdir.mkdir(parents=True, exist_ok=True)

    models = {}
    for name, tag in RUNS:
        m, cfg = RUN.load_run(a.prefix + name if a.prefix else tag)
        models[name] = m
        print(f"loaded {name} ({cfg['model']}, {m.n_params:,} params)")
    sets = {s["set"]: s for s in DT.load_sets()}
    index = {}

    for tex in a.textures:
        e = sets[tex]
        alb, rough, ao, metal = DT.load_arrays(e)
        H, W = rough.shape
        img = torch.from_numpy(alb.astype(np.float32) / 255.0).permute(2, 0, 1)
        gt = np.stack([rough, ao, metal], -1).astype(np.float32) / 255.0
        print(f"{tex}: {W}x{H}, has_ao={e['has_ao']}, has_metalness={e['has_metalness']}")

        preds = {}
        for name, m in models.items():
            y = INF.full_map(m, img, mode="circular", tile=a.tile)
            preds[name] = y.permute(1, 2, 0).numpy()
            print("  predicted", name)

        s = min(a.crop, H, W)
        y0, x0 = (H - s) // 2, (W - s) // 2
        sl = np.s_[y0 : y0 + s, x0 : x0 + s]
        alb_c = alb[sl].astype(np.float32) / 255.0
        gt_c = gt[sl]
        pr_c = {k: v[sl] for k, v in preds.items()}

        stem = tex.replace("#", "_").replace(" ", "_")
        Image.fromarray(to_u8(alb_c)).save(outdir / f"{stem}_albedo.png")

        rows = [("GROUND TRUTH", gt_c)] + [(k.upper(), pr_c[k]) for k, _ in RUNS]

        # ---- per-map strips: GT then every model, left to right --------------
        for ci, ch in enumerate(CHANNELS):
            tiles = [label(Image.fromarray(to_u8(r[1][..., ci]), "L").convert("RGB"), r[0]) for r in rows]
            w = sum(t.width for t in tiles)
            strip = Image.new("RGB", (w, tiles[0].height), (24, 24, 24))
            x = 0
            for t in tiles:
                strip.paste(t, (x, 0))
                x += t.width
            strip.save(outdir / f"{stem}_{ch}.png")

        # ---- one contact sheet: rows = the three maps, columns = GT + models --
        tw = 320
        tiles = []
        for ci, ch in enumerate(CHANNELS):
            for name, val in rows:
                im = Image.fromarray(to_u8(val[..., ci]), "L").convert("RGB").resize((tw, tw), Image.NEAREST)
                tiles.append(label(im, f"{name} / {ch}"))
        ncol = len(rows)
        th = tiles[0].height
        sheet = Image.new("RGB", (ncol * tw, 3 * th + 30), (24, 24, 24))
        ImageDraw.Draw(sheet).text(
            (6, 6), f"{tex}   centre {s}x{s}   columns: ground truth, then each model   rows: roughness, AO, metalness",
            fill=(235, 235, 235), font=font(18),
        )
        for r in range(3):
            for c in range(ncol):
                sheet.paste(tiles[r * ncol + c], (c * tw, 30 + r * th))
        sheet.save(outdir / f"{stem}_all.png")

        e_mae = {k: [float(np.abs(pr_c[k][..., i] - gt_c[..., i]).mean()) for i in range(3)] for k in pr_c}
        index[tex] = dict(size=[int(W), int(H)], centre=s, mae=e_mae)
        print("  MAE:", {k: [round(x, 4) for x in v] for k, v in e_mae.items()})

    (outdir / "index.json").write_text(json.dumps(index, indent=1))
    print("\nwrote", OUT)


if __name__ == "__main__":
    main()



