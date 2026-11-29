"""The four ways to spend this idea's speed, measured against the exact output and the truth."""
import sys
import time

import numpy as np
import torch

sys.path.insert(0, ".")
from pbrnet import data as DT
from pbrnet import infer as INF
from pbrnet import runs as RUN

torch.set_num_threads(6)
model, cfg = RUN.load_run("r18_convgate_noblur")
model.eval()
texs = ["AHM_handsaw_wood", "AA3_cauldron", "Bricks075B#1K", "AHT_rough_wood", "AHM_metal_trash_can"]
print(f"{'texture':22s}{'s':>3s}{'time':>7s}  vs exact mae r/a/m      vs truth mae r/a/m")

for tex in texs:
    e = [x for x in DT.load_sets() if x["set"] == tex][0]
    alb, rough, ao, metal = DT.load_arrays(e)
    img = torch.from_numpy(alb.astype(np.float32) / 255.0).permute(2, 0, 1)
    gt = torch.from_numpy(
        np.stack([rough, ao, metal], -1).astype(np.float32) / 255.0
    ).permute(2, 0, 1)
    t0 = time.perf_counter()
    y0 = INF.full_map(model, img, "circular")
    t_exact = time.perf_counter() - t0
    m = (y0 - gt).abs().mean((1, 2)).numpy()
    print(f"{tex:22s}{'-':>3s}{t_exact:7.2f}  {'exact':22s}   {m[0]:.4f}/{m[1]:.4f}/{m[2]:.4f}")
    for co in (False, True):
        for s in (2, 4):
            t0 = time.perf_counter()
            y = INF.blended_input_map(model, img, "circular", stride=s, coarse_out=co)
            t = time.perf_counter() - t0
            d = (y - y0).abs().mean((1, 2)).numpy()
            m = (y - gt).abs().mean((1, 2)).numpy()
            lab = f"{'desc-lerp' if not co else 'all-coarse'} s{s}"
            print(f"{'':22s}{s:>3d}{t:7.2f}  {d[0]:.4f}/{d[1]:.4f}/{d[2]:.4f}     "
                  f"{m[0]:.4f}/{m[1]:.4f}/{m[2]:.4f}   {lab}")
