"""What range does the photometric augmentation actually put into the model's input?

Forces both jitter branches on (gain 1.5, gamma 0.7 and 1.45) and reports the max the batch reaches
against the 1.0 ceiling that an 8-bit input can have at inference. Also checks the 54-number statistics
block, which is scaled by the same gain and tint.
"""
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "work"))
import tg_train as T  # noqa: E402

T.DATA = T.ROOT / "data"
T.POOL = T.DATA / "baseline_pool"
T.DT.DATA = T.DATA
d = T.GPUData("train", True, True, True)
B = 512
rng = np.random.default_rng(0)
sel = np.sort(d.idx[rng.integers(0, len(d.idx), B)])
perms = [(p[:, None] * 3 + np.arange(3)[None, :]).reshape(-1).astype(np.int32)
         for _, p in T.D.permutations()]
ones_tint = np.ones((B, 3), np.float32)
ones = np.ones(B, np.float32)
zeros = np.zeros(B, np.float32)

for label, gain, gam, gmask in (("plain (no jitter)", 1.0, 1.0, 0.0),
                                ("gain 1.5 only", 1.5, 1.0, 0.0),
                                ("gain 1.5 + gamma 0.70", 1.5, 0.70, 1.0),
                                ("gain 1.5 + gamma 1.45", 1.5, 1.45, 1.0),
                                ("gain 1.5 + gamma 1.45, tint 1.2", 1.5, 1.45, 1.0)):
    tint = np.full((B, 3), 1.2 if "tint" in label else 1.0, np.float32)
    x, y, gt = T.build_batch(d, T.Tensor(sel.astype(np.int32)), 0, T.Tensor(tint),
                             T.Tensor(np.full(B, gain, np.float32)),
                             T.Tensor(np.full(B, gmask, np.float32)),
                             T.Tensor(np.full(B, gam, np.float32)), T.Tensor(zeros),
                             [T.Tensor(perms[0])], d.zero_idx, B)
    v = x.numpy()
    samples = v[:, 3:672]
    print(f"  {label:34s} samples max {samples.max():.3f}  frac>1 {(samples > 1).mean() * 100:5.1f}%"
          f"   stats max {v[:, 699:753].max():.3f}  frac>1 {(v[:, 699:753] > 1).mean() * 100:5.1f}%")
