"""Inventory the out-of-input test samples under copyrighted_nocommit/.

Nothing here is training data: these are hand-painted game textures (Bethesda assets), an entirely
different distribution from the ambientCG scans the model saw, and the metalness hints are the operator
saying what each one is supposed to look like.
"""
import sys
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
BASE = ROOT / "copyrighted_nocommit"
sys.path.insert(0, str(ROOT / "work"))


def load(path):
    im = Image.open(path)
    return im


def stats(a, name):
    a = np.asarray(a)
    if a.ndim == 3:
        a = a[..., 0]
    vals, counts = np.unique(a, return_counts=True)
    top = ", ".join(f"{v}:{c}" for v, c in list(zip(vals, counts))[-4:])
    frac = float((a > 127).mean())
    print(f"    {name}: {a.dtype} {a.shape} frac>127 {frac:.4f}  values {vals[:4]}..{vals[-2:]} top({top})")


for folder in ["test_nometal", "test_yesmetal"]:
    d = BASE / folder
    files = sorted(p for p in d.iterdir() if p.is_file())
    albedos = [p for p in files if "_XX_metalhint" not in p.name]
    hints = [p for p in files if "_XX_metalhint" in p.name]
    print(f"\n{folder}: {len(albedos)} albedo, {len(hints)} hints")
    for p in albedos:
        im = load(p)
        a = np.asarray(im.convert("RGB"))
        h = [q for q in hints if q.name.startswith(p.stem + "_XX_metalhint")]
        print(f"  {p.name}: {im.mode} {im.size}, rgb mean {a.mean():.1f}, "
              f"sat-pixels(alpha) {im.mode in ('RGBA', 'LA')}")
        if h:
            hm = load(h[0])
            stats(np.asarray(hm.convert("L")), f"hint {h[0].name} ({hm.mode} {hm.size})")
