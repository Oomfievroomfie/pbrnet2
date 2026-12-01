"""Inside a TinyJit, which part of 'backward + in-place update' fails to replay?

Three toy variants, all five steps, all compared against the same arithmetic in numpy:
  A  no backward: the gradient is the input, p <- p - st[0] * g       (stores only)
  B  backward through a scalar loss, update uses p.grad               (the trainer's shape)
  C  backward, update written with no in-place stores (p rebound)      (control: no store at all)
"""
import sys
from pathlib import Path

import numpy as np
from tinygrad import Tensor, TinyJit
from tinygrad.helpers import Context

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "work"))

rng = np.random.default_rng(0)
gs = rng.normal(0, 1e-2, (5, 2, 3)).astype(np.float32)
w0 = np.zeros((2, 3), dtype=np.float32)

# ---- A: no backward, store only
pa = Tensor(w0.copy())


@TinyJit
def step_a(g):
    pa.assign(pa - g * 0.5)
    return pa.realize()


# ---- B: backward, store
pb = Tensor(w0.copy())


@TinyJit
def step_b(g):
    loss = (pb * g).sum()
    pb.grad = None
    loss.backward()
    pb.assign(pb - pb.grad * 0.5)
    return loss


# ---- C: backward, no store (pure functional - the parameter is rebound on the host instead)
pc = Tensor(w0.copy())


@TinyJit
def step_c(g):
    loss = (pc * g).sum()
    pc.grad = None
    loss.backward()
    return loss, pc.grad


na = w0.copy()
nb = w0.copy()
for s in range(5):
    na = na - gs[s] * 0.5
    with Context(TRAINING=1):
        step_a(Tensor(gs[s])).realize()
    print(f"step {s + 1}: A numpy {na.reshape(-1)[:2]}  tg {pa.numpy().reshape(-1)[:2]}")

print()
for s in range(5):
    nb = nb - nb * 0             # B has no simple closed form; compare gradients instead
    with Context(TRAINING=1):
        loss_b = step_b(Tensor(gs[s]))
        loss_b.realize()
    print(f"step {s + 1}: B tg {pb.numpy().reshape(-1)[:2]}  expected delta {-0.5 * gs[s].reshape(-1)[:2]}")

print()
for s in range(5):
    with Context(TRAINING=1):
        loss, g = step_c(Tensor(gs[s]))
        g.realize()
    print(f"step {s + 1}: C grad {g.numpy().reshape(-1)[:2]}  expected {gs[s].reshape(-1)[:2]}")
