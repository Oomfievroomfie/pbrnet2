"""Is my batch the same batch work/train.py builds?

Both samplers use numpy default_rng(seed) and draw masks in the same order, so with the same seed the two
should agree elementwise up to float noise. Anything that does not is a batch difference, not a training
difference.
"""
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "work"))
import train as T  # noqa: E402
from pbrnet import data as DT  # noqa: E402
from pbrnet import descriptor as D  # noqa: E402
from pbrnet import models as M  # noqa: E402
from tg_train import GPUData, numpy_batch  # noqa: E402

torch.manual_seed(0)
np.random.seed(0)
splits = DT.make_splits()
model = M.build("descrconvgate_stat9hint2st2")
B = 256

torch.manual_seed(0)
np.random.seed(0)
batcher = T.PoolBatcher(
    splits["train"], B, 0,
    cfg=dict(blur_p=0.0, tint_p=0.5, hint_p=0.5, dihedral=True, expo=True, gate=True,
             stat_dropout=0.0, stats_scale=True, stats_aug=True, gate_cont=False),
    stats=True, colour=True, stathead=None)
wtab = T.load_set_weights()
w = T.set_weight_vector(DT.load_sets(), wtab)[batcher.setidx]
batcher.cumw = np.cumsum(w / w.sum())

rng = np.random.default_rng(0)
data = GPUData("train", True, True, True)
perms = [(p[:, None] * 3 + np.arange(3)[None, :]).reshape(-1).astype(np.int32)
         for _, p in D.permutations()]

for bi in range(3):
    x_t, y_t, _ = batcher.sample()
    sel = data.draw(B, rng)
    k, tint, gain, gmask, gam, hmask = data.picks(B, rng, perms, 0.5, 0.5, True)
    x_m = numpy_batch(data, sel, k, tint, gain, gmask, gam, hmask, perms)
    x_t = x_t.numpy()
    print(f"batch {bi}: sel identical {np.array_equal(sel, np.sort(batcher.idx[np.searchsorted(batcher.cumw, 0)] * 0) + 0) if False else ''}"
          f"perm k={k}")
    blocks = [("hint", 0, 3), ("samples", 3, 672), ("chroma", 672, 699), ("stats", 699, 753)]
    for name, lo, hi in blocks:
        d = np.abs(x_t[:, lo:hi] - x_m[:, lo:hi])
        print(f"   {name:8s} max|diff| {d.max():.3e}  mean|diff| {d.mean():.3e}  "
              f"torch mean {x_t[:, lo:hi].mean():.4f}  mine {x_m[:, lo:hi].mean():.4f}")
    print(f"   hint==0.5 fraction torch {np.mean(np.abs(x_t[:, 0] - 0.5) < 1e-6):.3f} "
          f"mine {np.mean(np.abs(x_m[:, 0] - 0.5) < 1e-6):.3f}")
