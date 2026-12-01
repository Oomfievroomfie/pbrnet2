"""The fast/reference difference under expo: is it a uniform factor on a row, or a scattered one?"""
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "work"))
import train as T  # noqa: E402
from pbrnet import data as DT  # noqa: E402

B = 256
cfg = dict(blur_p=0.0, tint_p=0.5, hint_p=0.5, dihedral=True, expo=True, gate=True,
           stat_dropout=0.0, stats_scale=True, stats_aug=True, gate_cont=False)
ref = T.PoolBatcher(DT.make_splits()["train"], B, 0, cfg=cfg, stats=True, colour=True,
                    stathead=None, texture=False)
fast = T.PoolBatcher(DT.make_splits()["train"], B, 0, cfg=dict(cfg, fast_batch=True), stats=True,
                     colour=True, stathead=None, texture=False)
a = ref.sample()[0].numpy()[:, 3:672]
b = fast.sample_fast()[0].numpy()[:, 3:672]
rows = np.abs(a - b).max(1)
worst = int(np.argmax(rows))
m = (a[worst] > 0.02) & (b[worst] > 0.02)
r = b[worst][m] / a[worst][m]
print(f"worst row {worst}: ratio fast/ref  min {r.min():.4f} max {r.max():.4f} mean {r.mean():.4f}")
sat_a = (a[worst] >= 0.999).sum()
sat_b = (b[worst] >= 0.999).sum()
print(f"  saturated elements: ref {sat_a}, fast {sat_b} of 669")
print(f"  rows differing >1e-6: {(rows > 1e-6).sum()} of {B}")
q = np.percentile(np.abs(a - b).max(1), [50, 90, 100])
print(f"  per-row max|diff| p50 {q[0]:.4f} p90 {q[1]:.4f} max {q[2]:.4f}")
