"""Look at the AM_BP1 / AM_BP3 canary pair: every channel, side by side, plus 1:1 crops and a signed
difference. Contact sheets hide 1-2 px structure, so the crops are nearest-upscaled.

Writes look/canary_*.png
"""
import sys
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "work"))
from pbrnet import data as DT  # noqa: E402

OUT = ROOT / "look"
OUT.mkdir(exist_ok=True)
PAIR = ("AM_BP1", "AM_BP3")


def gray(a):
    return np.repeat(a[..., None], 3, 2) if a.ndim == 2 else a


def sheet(rows, path, scale=1):
    """rows: list of (label, list of [h,w,3] uint8 images) -> one PNG band per row."""
    bands = []
    for label, imgs in rows:
        h = max(i.shape[0] for i in imgs)
        w = sum(i.shape[1] for i in imgs) + 8 * (len(imgs) - 1)
        band = np.full((h, w, 3), 40, np.uint8)
        x = 0
        for i in imgs:
            band[:i.shape[0], x:x + i.shape[1]] = i
            x += i.shape[1] + 8
        bands.append(band)
    w = max(b.shape[1] for b in bands)
    h = sum(b.shape[0] for b in bands) + 6 * (len(bands) - 1)
    out = np.full((h, w, 3), 40, np.uint8)
    y = 0
    for b in bands:
        out[y:y + b.shape[0], :b.shape[1]] = b
        y += b.shape[0] + 6
    if scale != 1:
        out = np.repeat(np.repeat(out, scale, 0), scale, 1)
    Image.fromarray(out).save(path)
    print(f"wrote {path}  {out.shape[1]}x{out.shape[0]}")


def signed_diff(a, b):
    """Red where a > b, blue where b > a, grey where equal (luminance of each, so 2-D in and out)."""
    def lum(z):
        return (z.astype(np.float32) / 255.0) @ np.array([0.299, 0.587, 0.114], np.float32)
    d = lum(a) - lum(b)
    out = np.full(a.shape[:2] + (3,), 128, np.uint8)
    out[..., 0] = np.clip(128 + d * 255 * 3, 0, 255)
    out[..., 2] = np.clip(128 - d * 255 * 3, 0, 255)
    return out


def main():
    sets = {e["set"]: e for e in DT.load_sets()}
    data = {}
    for n in PAIR:
        alb, rough, ao, metal = DT.load_arrays(sets[n])
        data[n] = dict(alb=alb, rough=rough, ao=ao, metal=metal)
        print(f"{n}: alb {alb.shape} rough {rough.shape} ao {ao.shape} metal {metal.shape}")
    a, b = PAIR

    # 1. every channel, both images, at native size (the sheet is downscaled by the viewer, but the
    #    point here is the gross layout: object size, background darkness)
    for ch in ("alb", "rough", "ao", "metal"):
        sheet([(ch, [gray(data[a][ch]), gray(data[b][ch])])],
              OUT / f"canary_{ch}_pair.png")

    # 2. the albedos at 1:1 on a mid plate region, and their signed difference
    h, w = data[a]["alb"].shape[:2]
    boxes = {"plate": (int(h * 0.30), int(w * 0.25), 128),
             "rivet": (int(h * 0.46), int(w * 0.62), 96),
             "edge": (int(h * 0.15), int(w * 0.40), 96)}
    for name, (y0, x0, s) in boxes.items():
        ia = data[a]["alb"][y0:y0 + s, x0:x0 + s]
        ib = data[b]["alb"][y0:y0 + s, x0:x0 + s]
        sheet([(name, [ia, ib, signed_diff(ia, ib)])],
              OUT / f"canary_zoom_{name}.png", scale=3)

    # 3. how does one albedo map onto the other? fit BP3 = f(BP1) pointwise, bin by BP1 value
    x = data[a]["alb"].astype(np.float32) / 255.0
    y = data[b]["alb"].astype(np.float32) / 255.0
    lum_x = x @ np.array([0.299, 0.587, 0.114], np.float32)
    lum_y = y @ np.array([0.299, 0.587, 0.114], np.float32)
    print("\n  luminance mapping BP1 -> BP3, by BP1 luminance bin:")
    edges = np.linspace(0, 1, 11)
    for i in range(10):
        m = (lum_x >= edges[i]) & (lum_x < edges[i + 1])
        if m.sum() < 50:
            continue
        print(f"    BP1 luma {edges[i]:.1f}-{edges[i+1]:.1f}: n={int(m.sum()):7d}  "
              f"mean BP1 {lum_x[m].mean():.3f} -> BP3 {lum_y[m].mean():.3f}  "
              f"ratio {lum_y[m].mean() / max(lum_x[m].mean(), 1e-6):.3f}")
    print(f"\n  whole-image: BP1 luma {lum_x.mean():.3f} sd {lum_x.std():.3f}   "
          f"BP3 luma {lum_y.mean():.3f} sd {lum_y.std():.3f}")
    print(f"  max |BP1 - BP3| {np.abs(x - y).max():.3f}   mean |diff| {np.abs(x - y).mean():.4f}")

    # 4. are they pixel-aligned? cross-correlate a luminance patch over small shifts
    patch = lum_x[200:328, 120:248]
    best = None
    for dy in range(-6, 7):
        for dx in range(-6, 7):
            cand = lum_y[200 + dy:328 + dy, 120 + dx:248 + dx]
            e = float(np.abs(patch - cand).mean())
            if best is None or e < best[0]:
                best = (e, dy, dx)
    print(f"  best alignment BP3 vs BP1 over +-6 px: shift ({best[1]}, {best[2]}), "
          f"mean |diff| {best[0]:.4f} at that shift, "
          f"{float(np.abs(patch - lum_y[200:328, 120:248]).mean()):.4f} at zero shift")


if __name__ == "__main__":
    sys.exit(main())
