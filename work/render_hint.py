"""Render one texture's metalness at several hints, for looking at."""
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
tag = sys.argv[1]
tex = sys.argv[2]
crop = int(sys.argv[3]) if len(sys.argv) > 3 else 512
sets = {e["set"]: e for e in DT.load_sets()}
e = sets[tex]
alb, rough, ao, met = DT.load_arrays(e)
img = torch.from_numpy(alb.astype(np.float32) / 255.0).permute(2, 0, 1)
H, W = met.shape
s = min(crop, H, W)
y0, x0 = (H - s) // 2, (W - s) // 2
model, _ = RUN.load_run(tag)
model.eval()
panes = [label(Image.fromarray(to_u8(alb[y0:y0 + s, x0:x0 + s])), "albedo"),
         label(Image.fromarray(to_u8(met[y0:y0 + s, x0:x0 + s].astype(np.float32) / 255.0)),
               "GT metalness")]
for hint in (0.0, 0.5, 1.0):
    with torch.no_grad():
        y = INF.full_map(model, img, "circular", hint=hint)[2].numpy()
    panes.append(label(Image.fromarray(to_u8(y[y0:y0 + s, x0:x0 + s])), f"metalness hint {hint}"))
sheet = Image.new("RGB", (s * len(panes), s + 26), (24, 24, 24))
for i, p in enumerate(panes):
    sheet.paste(p, (i * s, 0))
fn = OUT / f"hint_{tex.replace(' ', '_').replace('#', '_')}_{tag}.png"
sheet.save(fn)
print("wrote", fn, sheet.size)
