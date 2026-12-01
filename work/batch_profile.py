"""Where do the 10.8 ms of batch construction go?

Reproduces PoolBatcher.sample's stages with a timer around each, so the fix is aimed at the actual cost
rather than at the whole function.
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
from pbrnet import descriptor as D  # noqa: E402

B = 1024
N = 20


def timeit(label, fn, n=N):
    fn()
    t0 = time.perf_counter()
    for _ in range(n):
        fn()
    dt = (time.perf_counter() - t0) / n
    print(f"  {label:44s} {dt * 1e3:7.2f} ms")
    return dt


def main():
    torch.set_num_threads(6)
    splits = DT.make_splits()
    cfg = dict(blur_p=0.0, tint_p=0.5, hint_p=0.5, dihedral=True, expo=True, gate=True,
               stat_dropout=0.0, stats_scale=True, stats_aug=True, gate_cont=False)
    b = T.PoolBatcher(splits["train"], B, 0, cfg=cfg, stats=True, colour=True,
                      stathead=None, texture=False)
    print(f"pool: desc {b.desc.shape} {b.desc.dtype}, {type(b.desc).__name__}")
    print(f"gstats {b.gstats.shape}, scales {b.stats_scales.shape if b.stats_scales is not None else None}")

    rng = np.random.default_rng(0)
    sel = np.sort(b.idx[rng.integers(0, len(b.idx), B)])

    timeit("full sample()", lambda: b.sample())
    timeit("desc gather (1024 rows of 672 fp16)", lambda: np.asarray(b.desc[sel], dtype=np.float32))
    timeit("tgt gather", lambda: np.asarray(b.tgt[sel], dtype=np.float32))
    timeit("setidx gather", lambda: b.setidx[sel])
    timeit("gstats_scales fancy index", lambda: b.stats_scales[b.setidx[sel], b.row_scale[sel]])
    d = np.asarray(b.desc[sel], dtype=np.float32)
    timeit("dihedral: reshape+permute copy", lambda: np.ascontiguousarray(d[:, 3:].reshape(B, 223, 3)[:, np.arange(223)]))
    dt = torch.from_numpy(d)
    timeit("colour_feats (torch)", lambda: D.colour_feats(dt))
    timeit("rng.integers(1024)", lambda: rng.integers(0, len(b.idx), B))
    timeit("rng.random(1024) x3", lambda: [rng.random(B) for _ in range(3)])
    # how big is the pool actually touched: is it resident?
    print(f"\n  desc mmap? {isinstance(b.desc, np.memmap)}  nbytes {b.desc.nbytes / 1e6:.0f} MB")


if __name__ == "__main__":
    main()
