"""Is the sample()/sample_fast() difference caused by the photometric jitter, or older than it?

Runs the same comparison with expo off. If the difference persists, it predates the clip.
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
               stat_dropout=0.0, stats_scale=True, stats_aug=True, gate_cont=False)
    ref = T.PoolBatcher(DT.make_splits()["train"], B, 0, cfg=cfg, stats=True, colour=True,
                        stathead=None, texture=False)
    fast = T.PoolBatcher(DT.make_splits()["train"], B, 0, cfg=dict(cfg, fast_batch=True), stats=True,
                         colour=True, stathead=None, texture=False)
    x1, y1, _ = ref.sample()
    out = fast.sample_fast()
    x2, y2 = out[0], out[1]
    d = np.abs(x1.numpy() - x2.numpy())
    print(f"expo={expo}: max|diff| {d.max():.3e}   rgb {d[:, 3:672].max():.3e}   "
          f"chroma {d[:, 672:699].max():.3e}   stats {d[:, 699:753].max():.3e}")
    if d.max() > 1e-6:
        bad = np.unravel_index(np.argmax(d[:, 3:672]), x1.shape[:2])[0]
        print(f"   worst row {bad}: ref rgb[0:6] {x1.numpy()[bad, 3:9]}  fast {x2.numpy()[bad, 3:9]}")
        print(f"   ref row rgb range {x1.numpy()[bad, 3:672].min():.3f}..{x1.numpy()[bad, 3:672].max():.3f}"
              f"   fast {x2.numpy()[bad, 3:672].min():.3f}..{x2.numpy()[bad, 3:672].max():.3f}")
