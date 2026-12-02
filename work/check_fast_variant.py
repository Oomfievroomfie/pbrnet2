"""Do sample() and sample_fast() agree, with and without the photometric jitter?

This compares the two CPU batch paths on the photometric chain only: the per-set summary block is off
(`stats=False`), because the 54-number statistics it existed for are gone (REPORT 8.28) and that branch now
raises. What is under test here is tint/gain/hue/saturation/gamma, which both paths still apply.
"""
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "work"))
import train as T  # noqa: E402
from pbrnet import data as DT  # noqa: E402

B = 256
for expo in (False, True):
    cfg = dict(blur_p=0.0, tint_p=0.5, hint_p=0.5, dihedral=True, expo=expo, gate=True,
               stat_dropout=0.0, stats_scale=False, stats_aug=False, gate_cont=False)
    ref = T.PoolBatcher(DT.make_splits()["train"], B, 0, cfg=cfg, stats=False, colour=True,
                        stathead=None, texture=False)
    fast = T.PoolBatcher(DT.make_splits()["train"], B, 0, cfg=dict(cfg, fast_batch=True), stats=False,
                         colour=True, stathead=None, texture=False)
    x1, y1, _ = ref.sample()
    out = fast.sample_fast()
    x2, y2 = out[0], out[1]
    d = np.abs(x1.numpy() - x2.numpy())
    print(f"expo={expo}: max|diff| {d.max():.3e}   rgb {d[:, 3:672].max():.3e}   "
          f"chroma {d[:, 672:699].max():.3e}   width {x1.shape[1]}")
    assert x1.shape == x2.shape, (x1.shape, x2.shape)
    if d.max() > 1e-6:
        bad = np.unravel_index(np.argmax(d[:, 3:672]), x1.shape[:2])[0]
        print(f"   worst row {bad}: ref rgb[0:6] {x1.numpy()[bad, 3:9]}  fast {x2.numpy()[bad, 3:9]}")
        print(f"   ref row rgb range {x1.numpy()[bad, 3:672].min():.3f}..{x1.numpy()[bad, 3:672].max():.3f}"
              f"   fast {x2.numpy()[bad, 3:672].min():.3f}..{x2.numpy()[bad, 3:672].max():.3f}")
