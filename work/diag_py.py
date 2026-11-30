"""Same values from the Python side: the extended image and the first three levels at the centre."""
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "work"))
from pbrnet import data as DT  # noqa: E402
from pbrnet import descriptor as D  # noqa: E402

TEX, SIZE, PX, PY = "AA3_cauldron", 96, 40, 30
sets = {e["set"]: e for e in DT.load_sets()}
alb, *_ = DT.load_arrays(sets[TEX])
H, W = alb.shape[:2]
y0, x0 = (H - SIZE) // 2, (W - SIZE) // 2
crop = alb[y0:y0 + SIZE, x0:x0 + SIZE]
print("rgba at pixel:", crop[PY, PX].tolist())
img = torch.from_numpy(crop.astype("float32") / 255.0).permute(2, 0, 1)
ext = D.extend_img(img[None], "circular")
print("ext dims:", ext.shape[-1], "x", ext.shape[-2])
print("py ext level0 at (PY+EXT, PX+EXT):",
      np.round(ext[0, :, PY + D.EXT, PX + D.EXT].numpy(), 4).tolist())
pyr = D.build_pyramid(ext, "circular")
for k in range(3):
    print(f"py level {k} centre:",
          np.round(pyr[k][0, :, PY + D.EXT, PX + D.EXT].numpy(), 4).tolist())
