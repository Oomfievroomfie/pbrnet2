"""Hint response of a trained run: tag as argv[1]."""
import sys

import numpy as np
import torch

sys.path.insert(0, ".")

from pbrnet import data as DT
from pbrnet import infer as INF
from pbrnet import runs as RUN

torch.set_num_threads(6)
tag = sys.argv[1] if len(sys.argv) > 1 else "r32_stat9hint"
sets = {e["set"]: e for e in DT.load_sets()}
model, _ = RUN.load_run(tag)
model.eval()

texs = ["Planks024C#1K", "AA3_cauldron", "AHM_painted_wooden_stool", "AHM_metal_trash_can",
        "Bricks075B#1K", "AA7_statue"]
print(f"{tag}: metalness mean at hint 0.0 / 0.5 / 1.0")
print(f"{'texture':26s}{'gt':>7s}   hint 0   0.5     1.0")
for tex in texs:
    e = sets[tex]
    alb, rough, ao, met = DT.load_arrays(e)
    img = torch.from_numpy(alb.astype(np.float32) / 255.0).permute(2, 0, 1)
    row = f"{tex:26s}{met.astype('float32').mean() / 255.0:7.3f}   "
    for hint in (0.0, 0.5, 1.0):
        with torch.no_grad():
            y = INF.full_map(model, img, "circular", hint=hint)
        row += f"{float(y[2].mean()):.3f}   "
    print(row)

mono = 0
for tex in list(sets)[:40]:
    e = sets[tex]
    alb, *_ = DT.load_arrays(e)
    img = torch.from_numpy(alb.astype(np.float32) / 255.0).permute(2, 0, 1)
    means = []
    for hint in (0.0, 0.5, 1.0):
        with torch.no_grad():
            means.append(float(INF.full_map(model, img, "circular", hint=hint)[2].mean()))
    if means[0] <= means[1] <= means[2]:
        mono += 1
print(f"monotone (hint 0 <= 0.5 <= 1) on {mono}/40 textures")
