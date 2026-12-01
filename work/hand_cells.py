"""Which cells of (object-shaped, has-metal) the hand-assembled half actually fills.

The model's error on bright non-metal objects is not explained by the global conditional - 92 % of the bright
pixels in the training data are non-metal, so the data does not say "bright implies metal". What the
hand-assembled half does say is a *layout* rule: the photographed object is the metal one, against a dark
background. So the question is whether the catalogue contains non-metal photographed objects at all.
"""
import json
import re
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parent.parent
sets = json.loads((ROOT / "data" / "sets.json").read_text())
prior = {r["set"]: r for r in json.loads((ROOT / "runs" / "data_prior.json").read_text())}
CACHE = ROOT / "data"


def hand(e):
    return not re.search(r"#[0-9]+K$", e["set"])


H = [e for e in sets if hand(e)]
print(f"hand-assembled sets: {len(H)}")
for label, f in (("carries metal", lambda e: prior[e["set"]]["mfrac"] > 0.01),
                 ("metal-free", lambda e: prior[e["set"]]["mfrac"] <= 0.01)):
    G = [e for e in H if f(e)]
    dark = sum(1 for e in G if prior[e["set"]]["lum"] < 0.35)
    bright = sum(1 for e in G if prior[e["set"]]["lum"] >= 0.55)
    print(f"  {label:14s} {len(G):3d}  (mean luminance <0.35: {dark:3d}, >=0.55: {bright:3d})")

# The layout signal: for each hand-assembled set, how much of the frame is metal, and is the metal a
# compact object (few large blobs) or a flat region? A silhouette mask has a small metal area with a high
# perimeter-to-area ratio, i.e. it looks nothing like a full-frame plate.
print("\nmetal-area distribution in the hand-assembled half (fraction of the frame that is metal):")
mf = np.array([prior[e["set"]]["mfrac"] for e in H])
for a, b in ((0, 0.01), (0.01, 0.1), (0.1, 0.4), (0.4, 0.7), (0.7, 1.01)):
    k = (mf >= a) & (mf < b)
    print(f"  {a:.2f}-{b:.2f}: {int(k.sum()):3d} sets")

# sheet of the metal-free hand-assembled sets: objects or plates?
M = [e for e in H if prior[e["set"]]["mfrac"] <= 0.01]
M = sorted(M, key=lambda e: -prior[e["set"]]["lum"])
cols, cell = 8, 110
rows = (min(len(M), 40) + cols - 1) // cols
im = Image.new("RGB", (cols * (cell + 4) + 4, rows * (cell + 16) + 4), (12, 12, 12))
d = ImageDraw.Draw(im)
try:
    font = ImageFont.load_default(size=11)
except Exception:
    font = ImageFont.load_default()
for i, e in enumerate(M[:40]):
    r, c = divmod(i, cols)
    alb = np.load(CACHE / e["cache"])["albedo"]
    im.paste(Image.fromarray(alb).resize((cell, cell), Image.BILINEAR),
             (4 + c * (cell + 4), 4 + r * (cell + 16) + 12))
    d.text((4 + c * (cell + 4), 4 + r * (cell + 16)), e["set"][:18], fill=(235, 235, 235), font=font)
im.save(ROOT / "look" / "data_hand_metal_free.png")
print(f"\nwrote look/data_hand_metal_free.png with the {min(len(M), 40)} brightest of the {len(M)} metal-free "
      f"hand-assembled sets")
