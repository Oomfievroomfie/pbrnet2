"""Is sample_fast identical to sample(), and how much faster is it?

Both are driven from the same RNG seed, so the draws (selection, permutation, tint, gain, gamma, hint
dropout) line up sample for sample; the outputs must then agree exactly.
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

B = 1024
cfg = dict(blur_p=0.0, tint_p=0.5, hint_p=0.5, dihedral=True, expo=True, gate=True,
           stat_dropout=0.0, stats_scale=True, stats_aug=True, gate_cont=False)


def main():
    torch.set_num_threads(6)
    splits = DT.make_splits()
    ref = T.PoolBatcher(splits["train"], B, 0, cfg=cfg, stats=True, colour=True,
                        stathead=None, texture=False)
    fast = T.PoolBatcher(splits["train"], B, 0, cfg=dict(cfg, fast_batch=True), stats=True,
                         colour=True, stathead=None, texture=False)

    x1, y1, _ = ref.sample()
    x2, y2, _, tex2 = fast.sample_fast()
    print(f"x shapes {tuple(x1.shape)} vs {tuple(x2.shape)}")
    d = np.abs(x1.numpy() - x2.numpy())
    print(f"max|diff| over the whole input: {d.max():.3e}   "
          f"mean {d.mean():.3e}   columns differing: {int((d.max(0) > 1e-6).sum())} of 753")
    print(f"target max|diff| {np.abs(y1.numpy() - y2.numpy()).max():.3e}")
    for lo, hi, name in [(0, 3, "hint"), (3, 672, "rgb samples"), (672, 699, "chroma"),
                         (699, 753, "stats")]:
        print(f"  {name:12s} max|diff| {d[:, lo:hi].max():.3e}")

    # determinism: same seed twice, same result
    a = T.PoolBatcher(splits["train"], B, 7, cfg=dict(cfg, fast_batch=True), stats=True,
                      colour=True, stathead=None, texture=False).sample_fast()[0].numpy()
    b = T.PoolBatcher(splits["train"], B, 7, cfg=dict(cfg, fast_batch=True), stats=True,
                      colour=True, stathead=None, texture=False).sample_fast()[0].numpy()
    print(f"fast path is deterministic for a seed: {np.array_equal(a, b)}")

    n = 30
    for name, fn in (("sample()", lambda: ref.sample()), ("sample_fast()", lambda: fast.sample_fast())):
        fn()
        t0 = time.perf_counter()
        for _ in range(n):
            fn()
        print(f"  {name:16s} {(time.perf_counter() - t0) / n * 1e3:6.2f} ms per batch")


if __name__ == "__main__":
    main()
