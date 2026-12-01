"""Does the BatchNorm running-statistic update replay inside a TinyJit?"""
import sys
from pathlib import Path

import numpy as np
import torch
from tinygrad import Tensor, TinyJit
from tinygrad.helpers import Context

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "work"))
from pbrnet import models as M  # noqa: E402
from tg_train import GPUModel  # noqa: E402

sd_t = torch.load(ROOT / "runs" / "r48_long" / "best.pt", map_location="cpu", weights_only=True)
sd = {k: v.numpy().astype(np.float32) for k, v in sd_t.items()}

rng = np.random.default_rng(0)
x_np = rng.random((64, 672), dtype=np.float32)

tm = M.build("descrconvgate_stat9hint2st2")
tm.load_state_dict(sd_t)
tm.train()

model = GPUModel(sd)
d = Tensor(x_np)


@TinyJit
def step(x):
    h = x[:, 3:3 + 243].reshape(-1, 81, 3).permute(0, 2, 1).reshape(-1, 3, 9, 9)
    h1 = model._bn_train(h.conv2d(model.c1, padding=0), model.bns[0]).relu()
    return h1.realize()


for k in range(1, 9):
    with torch.no_grad():
        tm._local(torch.from_numpy(x_np))
    with Context(TRAINING=1):
        step(d)
    rm, rv = model.bns[0][2].numpy(), model.bns[0][3].numpy()
    trm, trv = tm.b1.running_mean.numpy(), tm.b1.running_var.numpy()
    print(f"step {k}: tg rm[0] {rm[0]:.6f} torch {trm[0]:.6f}   tg rv[0] {rv[0]:.6f} torch {trv[0]:.6f}"
          f"   max|diff| {np.abs(rm - trm).max():.3e} {np.abs(rv - trv).max():.3e}")
