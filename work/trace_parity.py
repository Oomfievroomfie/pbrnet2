"""Find the element where train.py's sample() and tg_train's numpy mirror disagree after the clip.

Prints, for the worst element: the raw pool value, that row's tint/gain/gamma, and what each of the two
implementations did with it, so the difference is identified rather than guessed.
"""
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "work"))
import tg_train as T  # noqa: E402
import train as TR  # noqa: E402
from pbrnet import data as DT  # noqa: E402
from pbrnet import descriptor as D  # noqa: E402

T.DATA = T.ROOT / "data"
T.POOL = T.DATA / "baseline_pool"
T.DT.DATA = T.DATA
B = 64
cfg = dict(blur_p=0.0, tint_p=0.5, hint_p=0.5, dihedral=True, expo=True, gate=True,
           stat_dropout=0.0, stats_scale=True, stats_aug=True, gate_cont=False)
ref = TR.PoolBatcher(DT.make_splits()["train"], B, 0, cfg=cfg, stats=True, colour=True,
                     stathead=None, texture=False)
data = T.GPUData("train", True, True, True)
rng = np.random.default_rng(0)
perms = [(p[:, None] * 3 + np.arange(3)[None, :]).reshape(-1).astype(np.int32)
         for _, p in D.permutations()]
for attempt in range(6):
    x1 = ref.sample()[0].numpy()
    sel = data.draw(B, rng)
    k, tint, gain, gmask, gam, hmask = data.picks(B, rng, perms, 0.5, 0.5, True)
    x2 = T.numpy_batch(data, sel, k, tint, gain, gmask, gam, hmask, perms)
    d = np.abs(x1[:, 3:672] - x2[:, 3:672])
    if d.max() > 0.01:
        r, c = np.unravel_index(np.argmax(d), d.shape)
        print(f"attempt {attempt}: max|diff| {d.max():.4f} at row {r} sample-slot {c}")
        print(f"  ref {x1[r, 3 + c]:.6f}   mine {x2[r, 3 + c]:.6f}")
        print(f"  tint {tint[r]}  gain {gain[r]:.6f}  gamma {gam[r]:.6f}  gmask {gmask[r]:.0f}")
        raw = data.desc.numpy()[sel[r]][3:][perms[k][c]]
        print(f"  raw pool sample value {raw:.6f}")
        after_gain = np.clip(raw * 1.0 * gain[r], 0, 1)
        print(f"  expected: clip(raw*gain)={after_gain:.6f}  gamma->{np.clip(after_gain ** gam[r], 0, 1):.6f}")
        break
else:
    print("no disagreement above 0.01 in 6 attempts")
