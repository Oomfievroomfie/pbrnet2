"""Four-pane inspection: GT, two models, and the signed per-pixel error of each against GT.

Writes one sheet per texture: [GT | model A | model A-GT | model B | model B-GT].
Errors are shown on a fixed +-0.25 scale around mid-grey so both models are comparable.
"""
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


def to_u8(a):
    return (np.clip(a, 0.0, 1.0) * 255.0 + 0.5).astype(np.uint8)


def signed(e, lo=0.25):
    return to_u8(0.5 + np.clip(e, -lo, lo) / (2 * lo))


def label(img, text):
    f = ImageFont.load_default(size=20)
    strip = Image.new("RGB", (img.width, 26), (24, 24, 24))
    ImageDraw.Draw(strip).text((4, 3), text, fill=(235, 235, 235), font=f)
    out = Image.new("RGB", (img.width, img.height + 26), (24, 24, 24))
    out.paste(strip, (0, 0))
    out.paste(img, (0, 26))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tags", nargs="+", required=True)
    ap.add_argument("--textures", nargs="+", required=True)
    ap.add_argument("--channel", type=int, default=2)
    ap.add_argument("--crop", type=int, default=512)
    a = ap.parse_args()

    ch = a.channel
    entries = {e["set"]: e for e in DT.load_sets()}
    models = [(t, RUN.load_run(t)[0]) for t in a.tags]
    for name in a.textures:
        e = entries[name]
        alb, rough, ao, metal = DT.load_arrays(e)
        tgts = [rough.astype(np.float32) / 255.0, ao.astype(np.float32) / 255.0, metal.astype(np.float32) / 255.0]
        img = torch.from_numpy(alb.astype(np.float32) / 255.0).permute(2, 0, 1)
        H, W = img.shape[-2:]
        s = min(a.crop, H, W)
        y0, x0 = (H - s) // 2, (W - s) // 2
        gt = tgts[ch][y0 : y0 + s, x0 : x0 + s].astype(np.float32)
        panes = [label(Image.fromarray(to_u8(gt)), f"GT {NAMES[ch]}")]
        for tag, m in models:
            with torch.no_grad():
                INF.set_global(m, img)
                y = INF.full_map(m, img, "circular").numpy()
            p = y[ch, y0 : y0 + s, x0 : x0 + s]
            err = np.abs(p - gt)
            panes.append(label(Image.fromarray(to_u8(p)), f"{tag}  mae {err.mean():.4f}"))
            panes.append(label(Image.fromarray(signed(p - gt)), f"{tag} - GT  (darker = under)"))
            print(f"{name} {tag} mae={err.mean():.5f} mse={(err**2).mean():.6f} "
                  f"bias={(p - gt).mean():+.5f} gt_mean={gt.mean():.4f} pred_mean={p.mean():.4f}")
        sheet = Image.new("RGB", (s * len(panes), s + 26), (24, 24, 24))
        for i, pn in enumerate(panes):
            sheet.paste(pn, (i * s, 0))
        fn = OUT / f"{name.replace(' ', '_').replace('#', '_')}_err_{NAMES[ch]}.png"
        sheet.save(fn)
        print("wrote", fn)


if __name__ == "__main__":
    main()
