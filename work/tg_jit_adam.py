"""Do Adam steps executed inside a TinyJit accumulate correctly?

A toy model whose gradient is an input, so the only thing under test is [backward -> ManualAdam] captured
in a jit: 5 calls must equal 5 torch steps on the same gradients.
"""
import sys
from pathlib import Path

import numpy as np
import torch
from tinygrad import Tensor, TinyJit
from tinygrad.helpers import Context

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "work"))
from tg_train import ManualAdam  # noqa: E402

rng = np.random.default_rng(0)
gs = rng.normal(0, 1e-2, (5, 2, 3)).astype(np.float32)
w0 = np.zeros((2, 3), dtype=np.float32)

tw = torch.nn.Parameter(torch.from_numpy(w0.copy()))
opt_t = torch.optim.Adam([tw], lr=3e-3)

p = Tensor(w0.copy())
opt = ManualAdam([p])


@TinyJit
def step_jit(g, st):
    loss = (p * g).sum()
    p.grad = None
    loss.backward()
    return loss + opt.apply(st, clip=0.0) * 0.0


with Context(TRAINING=1):
    for s in range(5):
        tw.grad = torch.from_numpy(gs[s].copy())
        loss_t = (tw * torch.from_numpy(gs[s])).sum()
        opt_t.step()
        r = step_jit(Tensor(gs[s]), Tensor(opt.step_size(3e-3)))
        r.realize()
        print(f"step {s + 1}: torch {tw.detach().numpy().reshape(-1)[:3]}  "
              f"tg {p.numpy().reshape(-1)[:3]}  loss torch {loss_t.item():.6f} tg {r.item():.6f}")
