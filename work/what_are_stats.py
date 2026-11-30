"""Exactly what the 54 statistics are: print every level, its size, the window taken, and what it measures."""
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "work"))
from pbrnet import data as DT  # noqa: E402
from pbrnet import descriptor as D  # noqa: E402

e = [s for s in DT.load_sets() if s["set"] == "AA3_cauldron"][0]
alb, rough, ao, metal = DT.load_arrays(e)
img = torch.from_numpy(alb.astype(np.float32) / 255.0).permute(2, 0, 1)[None]
H, W = img.shape[-2:]
ext = D.EXT
pyr = D.build_pyramid(D.extend_img(img, "circular", ext), "circular")
print(f"image {W}x{H}, EXT = {ext}, pyramid levels = {len(pyr)}")
print(f"{'level':>5s} {'level size':>11s} {'window taken':>22s} {'window size':>11s} "
      f"{'mean r':>7s} {'std r':>7s}")
for k, lv in enumerate(pyr):
    core = lv[:, :, ext : ext + H, ext : ext + W]
    print(f"{k:5d} {str(tuple(lv.shape[-2:])):>11s} "
          f"{f'[{ext}:{ext + H}, {ext}:{ext + W}]':>22s} {str(tuple(core.shape[-2:])):>11s} "
          f"{float(core[:, 0].mean()):7.4f} {float(core[:, 0].std(unbiased=False)):7.4f}")

print("\nso each level contributes 6 numbers:")
for c in range(3):
    print(f"  mean {('rgb'[c])}  = average of channel {c} over the window at that level")
    print(f"  std  {('rgb'[c])}  = spatial contrast of channel {c} at that level")
print("\n54 = 9 levels x 3 channels x (mean, std)")
print("the first six stored, in order, are:", [f"L0.{'rgb'[j % 3]}.{'std' if (j % 6) >= 3 else 'mean'}"
                                               for j in range(6)])
