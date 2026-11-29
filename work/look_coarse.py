"""Look at what the coarse lattice does: GT, exact, s2, s4, and the signed error of each."""
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont

sys.path.insert(0, ".")
from pbrnet import data as DT
from pbrnet import infer as INF
from pbrnet import runs as RUN

ROOT = Path(__file__).parent.parent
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
    torch.set_num_threads(6)
    model, _ = RUN.load_run("r18_convgate_noblur")
    model.eval()
    ch = int(sys.argv[1]) if len(sys.argv) > 1 else 2
    texs = sys.argv[2:] or ["AA3_cauldron", "AHM_Lantern_01_brass", "AHM_metal_trash_can"]
    sets = {e["set"]: e for e in DT.load_sets()}
    for tex in texs:
        e = sets[tex]
        alb, rough, ao, metal = DT.load_arrays(e)
        img = torch.from_numpy(alb.astype(np.float32) / 255.0).permute(2, 0, 1)
        gt = np.stack([rough, ao, metal], -1).astype(np.float32)[..., ch] / 255.0
        H, W = gt.shape
        s = min(512, H, W)
        y0, x0 = (H - s) // 2, (W - s) // 2
        g = gt[y0 : y0 + s, x0 : x0 + s]
        panes = [label(Image.fromarray(to_u8(g)), f"GT {NAMES[ch]}")]
        with torch.no_grad():
            for name, stride in (("exact", 1), ("s2", 2), ("s4", 4)):
                y = (INF.full_map(model, img, "circular") if stride == 1
                     else INF.coarse_map(model, img, "circular", stride)).numpy()[ch]
                p = y[y0 : y0 + s, x0 : x0 + s]
                mae = float(np.abs(p - g).mean())
                panes.append(label(Image.fromarray(to_u8(p)), f"{name}  mae {mae:.4f}"))
                panes.append(label(Image.fromarray(signed(p - g)), f"{name} - GT"))
                print(f"{tex} {name}: mae {mae:.5f} mse {float(((p - g) ** 2).mean()):.6f}")
        sheet = Image.new("RGB", (s * len(panes), s + 26), (24, 24, 24))
        for i, pn in enumerate(panes):
            sheet.paste(pn, (i * s, 0))
        fn = OUT / f"{tex.replace(' ', '_').replace('#', '_')}_coarse_{NAMES[ch]}.png"
        sheet.save(fn)
        print("wrote", fn)


if __name__ == "__main__":
    main()
