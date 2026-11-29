"""1:1 pixels on a small crop, nearest-upscaled, so a 1-2 pixel difference is actually visible."""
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
    f = ImageFont.load_default(size=18)
    strip = Image.new("RGB", (img.width, 24), (24, 24, 24))
    ImageDraw.Draw(strip).text((4, 3), text, fill=(235, 235, 235), font=f)
    out = Image.new("RGB", (img.width, img.height + 24), (24, 24, 24))
    out.paste(strip, (0, 0))
    out.paste(img, (0, 24))
    return out


torch.set_num_threads(6)
model, _ = RUN.load_run("r18_convgate_noblur")
model.eval()
tex = sys.argv[1]
ch = int(sys.argv[2])
crop = int(sys.argv[3]) if len(sys.argv) > 3 else 192
zoom = int(sys.argv[4]) if len(sys.argv) > 4 else 3
sets = {e["set"]: e for e in DT.load_sets()}
e = sets[tex]
alb, rough, ao, metal = DT.load_arrays(e)
img = torch.from_numpy(alb.astype(np.float32) / 255.0).permute(2, 0, 1)
gt = np.stack([rough, ao, metal], -1).astype(np.float32)[..., ch] / 255.0
H, W = gt.shape
y0, x0 = H // 2 - crop // 2, W // 2 - crop // 2
g = gt[y0 : y0 + crop, x0 : x0 + crop]
panes = [label(Image.fromarray(to_u8(g)), f"GT {NAMES[ch]}")]
with torch.no_grad():
    for name, stride in (("exact", 1), ("s2", 2), ("s4", 4)):
        y = (INF.full_map(model, img, "circular") if stride == 1
             else INF.coarse_map(model, img, "circular", stride)).numpy()[ch]
        p = y[y0 : y0 + crop, x0 : x0 + crop]
        print(f"{tex} {name}: mae {float(np.abs(p - g).mean()):.5f}")
        panes.append(label(Image.fromarray(to_u8(p)), f"{name}"))
        panes.append(label(Image.fromarray(to_u8(np.abs(p - g))), f"|{name}-GT|"))
sheet = Image.new("RGB", (crop * zoom * len(panes), crop * zoom + 24), (24, 24, 24))
for i, pn in enumerate(panes):
    sheet.paste(pn.resize((pn.width * zoom, pn.height * zoom), Image.NEAREST), (i * crop * zoom, 0))
fn = OUT / f"zoom_{tex.replace(' ', '_').replace('#', '_')}_{NAMES[ch]}.png"
sheet.save(fn)
print("wrote", fn, sheet.size)
