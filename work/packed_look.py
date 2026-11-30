"""Write the ORM-packed image exactly as the page displays it, so the packed view can be looked at.

Packing: R = AO, G = roughness, B = metalness (the page's `orm` option), uint8, same as the download.
"""
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "work"))
from pbrnet import data as DT  # noqa: E402
from pbrnet import infer as INF  # noqa: E402
from pbrnet import runs as RUN  # noqa: E402

TAG = "r33_stat9hint2"
TEXTURES = ["AA3_cauldron", "AHM_metal_trash_can", "AHT_rough_wood", "AA_ring2"]
OUT = ROOT / "look"

torch.set_num_threads(6)
model, cfg = RUN.load_run(TAG)
print(f"{TAG}: {cfg['model']}, {model.n_params:,} params")
sets = {s["set"]: s for s in DT.load_sets()}
OUT.mkdir(exist_ok=True)

for tex in TEXTURES:
    alb, rough, ao, metal = DT.load_arrays(sets[tex])
    H, W = rough.shape
    x = torch.from_numpy(alb.astype(np.float32) / 255.0).permute(2, 0, 1)
    y = INF.full_map(model, x, mode="circular", tile=512).permute(1, 2, 0).numpy()
    r, a, m = y[..., 0], y[..., 1], y[..., 2]
    assert (r.shape == rough.shape), (r.shape, rough.shape)
    packed = np.stack([a, r, m], -1)
    u8 = (np.clip(packed, 0, 1) * 255.0 + 0.5).astype(np.uint8)
    stem = tex.replace(" ", "_")
    Image.fromarray(u8).save(OUT / f"packed_{stem}.png")
    # also the isolated metalness, to compare against the blue channel by eye
    Image.fromarray((np.clip(m, 0, 1) * 255.0 + 0.5).astype(np.uint8), "L").save(OUT / f"packed_{stem}_metal.png")
    print(f"{tex}: {W}x{H}  metal mean {m.mean():.3f}  rough mean {r.mean():.3f}  "
          f"frac(metal>0.5) {(m > 0.5).mean():.3f}")
print("wrote", OUT)
