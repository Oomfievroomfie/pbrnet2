"""Where does a training step spend its time: building the batch, or the model?

A GPU only helps the second part. The batch path is numpy (pool gather, tint/gain, dihedral) plus the
statistics/fingerprint lookups; the model is a handful of small matmuls (756->192->128->64->64->3) on
1024 pixels. Measure both, on the real recipe.
"""
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "work"))
import train as T  # noqa: E402
from pbrnet import data as DT  # noqa: E402
from pbrnet import models as M  # noqa: E402


def main():
    torch.set_num_threads(6)
    splits = DT.make_splits()
    cfg = dict(blur_p=0.0, tint_p=0.5, hint_p=0.5, dihedral=True, expo=True, gate=True,
               stat_dropout=0.0, stats_scale=True, stats_aug=True, gate_cont=False)
    b = T.PoolBatcher(splits["train"], 1024, 0, cfg=cfg, stats=True, colour=True,
                      stathead=None, texture=False)
    model = M.build("descrconvgate_stat9hint2st2")
    model.train()
    lossf = T.make_loss("huber", 0.1, (1.0, 1.0, 1.0))
    opt = torch.optim.AdamW(model.parameters(), lr=3e-3)

    # warm up
    x, y, ms = b.sample()
    out = model(x)
    loss = lossf(out, y)
    loss = loss + 1.0 * torch.nn.functional.mse_loss(model.gate(x), b.last_gate)
    loss.backward()
    opt.zero_grad(set_to_none=True)

    n = 20
    t_s = t_m = 0.0
    for _ in range(n):
        t0 = time.perf_counter()
        x, y, ms = b.sample()
        t1 = time.perf_counter()
        out = model(x)
        loss = lossf(out, y)
        loss = loss + 1.0 * torch.nn.functional.mse_loss(model.gate(x), b.last_gate)
        loss.backward()
        opt.step()
        opt.zero_grad(set_to_none=True)
        t2 = time.perf_counter()
        t_s += t1 - t0
        t_m += t2 - t1
    t_s, t_m = t_s / n, t_m / n
    print(f"batch construction {t_s * 1e3:7.1f} ms   model fwd+bwd {t_m * 1e3:7.1f} ms   "
          f"total {(t_s + t_m) * 1e3:7.1f} ms")
    print(f"batch is {100 * t_s / (t_s + t_m):.0f}% of the step")

    # the matmul alone, at the trunk's shapes
    x = torch.randn(1024, 756)
    w = torch.randn(192, 756)
    for _ in range(3):
        y1 = x @ w.T
    t0 = time.perf_counter()
    for _ in range(50):
        y1 = x @ w.T
    dt = (time.perf_counter() - t0) / 50
    print(f"trunk layer 0 matmul (1024x756 @ 756x192): {dt * 1e3:.3f} ms  "
          f"{2 * 1024 * 756 * 192 / dt / 1e9:.1f} GFLOP/s")
    big = torch.randn(2048, 2048)
    bigw = torch.randn(2048, 2048)
    for _ in range(3):
        z = big @ bigw
    t0 = time.perf_counter()
    for _ in range(5):
        z = big @ bigw
    dt = (time.perf_counter() - t0) / 5
    print(f"torch CPU 2048^3 matmul: {dt * 1e3:.1f} ms  {2 * 2048 ** 3 / dt / 1e9:.1f} GFLOP/s")


if __name__ == "__main__":
    main()
