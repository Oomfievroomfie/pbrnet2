"""Does the hint act as a control? Response of the metalness map to hint 0 / 0.5 / 1."""
import sys

import numpy as np

sys.path.insert(0, ".")
import torch

from pbrnet import data as DT
from pbrnet import infer as INF
from pbrnet import runs as RUN

torch.set_num_threads(6)
sets = {e["set"]: e for e in DT.load_sets()}
model, _ = RUN.load_run("r32_stat9hint")
model.eval()

texs = ["Planks024C#1K", "AA3_cauldron", "AHM_painted_wooden_stool", "AHM_metal_trash_can",
        "Bricks075B#1K", "AA7_statue"]
print(f"{'texture':26s}{'gt mean':>9s}   metalness mean at hint 0.0 / 0.5 / 1.0")
for tex in texs:
    e = sets[tex]
    alb, rough, ao, met = DT.load_arrays(e)
    gt = met.astype(np.float32).mean() / 255.0
    img = torch.from_numpy(alb.astype(np.float32) / 255.0).permute(2, 0, 1)
    row = f"{tex:26s}{gt:9.3f}   "
    for hint in (0.0, 0.5, 1.0):
        with torch.no_grad():
            y = INF.full_map(model, img, "circular", hint=hint)
        p = y[2]
        row += f"{float(p.mean()):.3f} "
        if hint == 1.0:
            row += f" (frac>0.5 {float((p > 0.5).float().mean()):.2f})"
    print(row)

# is the response monotone across many sets?
pts = len(texs)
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
print(f"\nmonotone response (hint 0 <= 0.5 <= 1) on {mono}/40 sampled textures")
