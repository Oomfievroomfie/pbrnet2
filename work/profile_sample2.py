"""The single-gather descriptor assembly, verified equal, versus the row-by-row version.

Also sweeps the row-block size, because the current path uses 16 rows, which the profile suggests is
well below the efficient size.
"""
import sys
import time

import torch

sys.path.insert(0, ".")
from pbrnet import descriptor as D

torch.set_num_threads(6)
H = W = 1024
ext = D.EXT
img = torch.rand(1, 3, H, W)
pyr = D.build_pyramid(D.extend_img(img, "circular"), "circular")
He, We = pyr[0].shape[-2], pyr[0].shape[-1]
levels = torch.stack([lv[0] for lv in pyr])            # [9,3,He,We]
flat = levels.reshape(-1)                              # element index = (l*3+c)*(He*We) + (y+ext)*We + (x+ext)
offs = torch.tensor(
    [(l, dy[i], dx[i]) for l, (dy, dx) in enumerate(D.OFFSETS) for i in range(len(dy))],
    dtype=torch.long,
)
n_off = offs.shape[0]
print("levels", tuple(levels.shape), "offsets", n_off)


def fast(ys, xs, hint):
    N = len(ys)
    yy = (ys[:, None] + offs[:, 1][None, :]) % H + ext
    xx = (xs[:, None] + offs[:, 2][None, :]) % W + ext
    idx = (offs[:, 0][None, :] * 3) * (He * We) + yy * We + xx
    out = torch.empty(N, n_off, 3)
    for c in range(3):
        out[:, :, c] = torch.gather(flat, 0, (idx + c * He * We).reshape(-1)).reshape(N, n_off)
    h = hint[:, None].expand(-1, 3)
    return torch.cat([h, out.reshape(N, -1)], 1)


for rows in (8, 16, 32, 64, 128, 256):
    N = rows * W
    ys = torch.arange(0, rows).repeat_interleave(W)
    xs = torch.arange(0, W).repeat(rows)
    hint = torch.full((N,), 0.5)
    with torch.no_grad():
        ref = D.sample_exact(pyr, ys, xs, H, W, "circular", hint)
    best_ref = best_fast = 1e9
    got = None
    for _ in range(2):
        t0 = time.perf_counter()
        with torch.no_grad():
            D.sample_exact(pyr, ys, xs, H, W, "circular", hint)
        best_ref = min(best_ref, time.perf_counter() - t0)
        t0 = time.perf_counter()
        with torch.no_grad():
            got = fast(ys, xs, hint)
        best_fast = min(best_fast, time.perf_counter() - t0)
    same = torch.equal(ref, got)
    print(f"  {rows:4d} rows  current {best_ref / N * 1e6:5.2f} us/px   "
          f"one-gather {best_fast / N * 1e6:5.2f} us/px   speedup {best_ref / best_fast:4.2f}x   "
          f"bit-identical {same}")
    if not same:
        print("    max |diff|", float((ref - got).abs().max()))
