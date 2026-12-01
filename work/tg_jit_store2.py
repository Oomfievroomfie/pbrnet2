"""backward() + an in-place parameter store, inside a TinyJit, with the store reachable from the returned
value (the trainer's exact shape). Five calls against the same arithmetic done in numpy.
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

p = Tensor(w0.copy())


@TinyJit
def step(g):
    loss = (p * g).sum()
    p.grad = None
    loss.backward()
    p.assign(p - p.grad * 0.5)
    # make the store reachable from the return value, like the trainer's `loss + upd * 0.0`
    return loss + p.flatten()[0] * 0.0


ref = w0.copy()
for s in range(5):
    ref = ref - gs[s] * 0.5
    with Context(TRAINING=1):
        step(Tensor(gs[s])).realize()
    got = p.numpy()
    print(f"step {s + 1}: numpy {ref.reshape(-1)[:2]}  tg {got.reshape(-1)[:2]}  "
          f"max|diff| {np.abs(got - ref).max():.3e}")
