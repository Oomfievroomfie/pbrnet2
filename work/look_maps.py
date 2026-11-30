"""Large 1:1 panes for looking: GT, then each run's map. No averaging, no error panes."""
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont

sys.path.insert(0, ".")
from pbrnet import data as DT
from pbrnet import infer as INF
from pbrnet import runs as RUN

OUT = Path(__file__).parent.parent / "look"
NAMES = ["roughness", "AO", "metalness"]


def to_u8(a):
    return (np.clip(a, 0.0, 1.0) * 255.0 + 0.5).astype(np.uint8)


def label(img, text):
    f = ImageFont.load_default(size=20)
    strip = Image.new("RGB", (img.width, 26), (24, 24, 24))
    ImageDraw.Draw(strip).text((4, 3), text, fill=(235, 235, 235), font=f)
    out = Image.new("RGB", (img.width, img.height + 26), (24, 24, 24))
    out.paste(strip, (0, 0))
    out.paste(img, (0, 26))
    return out


torch.set_num_threads(6)
tex = sys.argv[1]
ch = int(sys.argv[2]) if len(sys.argv) > 2 else 2
crop = int(sys.argv[3]) if len(sys.argv) > 3 else 512
tags = sys.argv[4:]
sets = {e["set"]: e for e in DT.load_sets()}
e = sets[tex]
alb, rough, ao, metal = DT.load_arrays(e)
img = torch.from_numpy(alb.astype(np.float32) / 255.0).permute(2, 0, 1)
gt = np.stack([rough, ao, metal], -1).astype(np.float32)[..., ch] / 255.0
H, W = gt.shape
s = min(crop, H, W)
y0, x0 = (H - s) // 2, (W - s) // 2
panes = [label(Image.fromarray(to_u8(gt[y0 : y0 + s, x0 : x0 + s])), f"GT {NAMES[ch]}")]
for tag in tags:
    m, _ = RUN.load_run(tag)
    m.eval()
    with torch.no_grad():
        y = INF.full_map(m, img, "circular").numpy()[ch]
    panes.append(label(Image.fromarray(to_u8(y[y0 : y0 + s, x0 : x0 + s])), tag))
sheet = Image.new("RGB", (s * len(panes), s + 26), (24, 24, 24))
for i, pn in enumerate(panes):
    sheet.paste(pn, (i * s, 0))
fn = OUT / f"look_{tex.replace(' ', '_').replace('#', '_')}_{NAMES[ch]}.png"
sheet.save(fn)
print("wrote", fn, sheet.size)
