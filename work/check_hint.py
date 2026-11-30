"""Smoke test: the hint reaches the model, and the bulk evaluation is unchanged at 0.5."""
import sys

import numpy as np

sys.path.insert(0, ".")
import torch

from pbrnet import data as DT
from pbrnet import evaluate as EV
from pbrnet import infer as INF
from pbrnet import runs as RUN

torch.set_num_threads(6)
model, _ = RUN.load_run("r31_stat9")
model.eval()
pts = EV.points_for("hold", DT.make_splits())[:2]
for hint in (0.5, 0.0, 1.0):
    out = EV.evaluate(model, "hold", DT.make_splits(), points=pts, hint=hint)
    print(f"r31_stat9 at hint {hint}: metalness mse {out['mse'][2]:.5f} (no hint channel, should not move)")

# inference path takes the hint
e = [x for x in DT.load_sets() if x["set"] == "AA3_cauldron"][0]
alb, *_ = DT.load_arrays(e)
img = torch.from_numpy(alb.astype(np.float32) / 255.0).permute(2, 0, 1)
for hint in (0.5, 0.0, 1.0):
    y = INF.full_map(model, img, "circular", hint=hint)
    print(f"full_map hint {hint}: metalness mean {float(y[2].mean()):.4f}")

# and the new hint-aware model builds
m2 = __import__("pbrnet.models", fromlist=["REGISTRY"]).REGISTRY["descrconvgate_stat9hint"]()
print("hint-aware params", sum(p.numel() for p in m2.parameters()))
x = torch.rand(3, 753)
x[:, :3] = 1.0
y1 = m2(x)
x[:, :3] = 0.0
y0 = m2(x)
print("untrained hint response metalness:", round(float(y0[:, 2].mean()), 4), "->",
      round(float(y1[:, 2].mean()), 4))
