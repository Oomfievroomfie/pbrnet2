"""Inside sample_exact: how much of the descriptor time is arithmetic and how much is overhead?"""
import sys
import time

import torch

sys.path.insert(0, ".")
from pbrnet import descriptor as D

torch.set_num_threads(6)
H = W = 1024
img = torch.rand(1, 3, H, W)
pyr = D.build_pyramid(D.extend_img(img, "circular"), "circular")
ext = D.EXT
n_off = sum(len(dy) for dy, dx in D.OFFSETS)

for rows in (16, 64):
    N = rows * W
    ys = torch.arange(0, rows).repeat_interleave(W)
    xs = torch.arange(0, W).repeat(rows)
    print(f"\nblock {rows} rows -> {N} px")

    t0 = time.perf_counter()
    with torch.no_grad():
        d = D.sample_exact(pyr, ys, xs, H, W, "circular", torch.full((N,), 0.5))
    t_all = time.perf_counter() - t0
    print(f"  sample_exact total          {t_all * 1e3:7.1f} ms  -> {t_all / N * 1e6:.2f} us/px")

    # the same work with every offset gathered from one flattened table, three gathers total
    flat = torch.stack([lv[0] for lv in pyr]).reshape(len(pyr), 3, -1)  # [9,3,He*We]
    He, We = pyr[0].shape[-2], pyr[0].shape[-1]
    offs = torch.tensor([(l, dy[i], dx[i]) for l, (dy, dx) in enumerate(D.OFFSETS)
                         for i in range(len(dy))], dtype=torch.long)
    t0 = time.perf_counter()
    with torch.no_grad():
        yy = (ys[:, None] + offs[:, 1][None, :]) % H
        xx = (xs[:, None] + offs[:, 2][None, :]) % W
        idx = (offs[:, 0][None, :] * 3) * (He * We) + yy * We + xx
        for c in range(3):
            got = torch.gather(flat.reshape(-1), 0, (idx + c * He * We).reshape(-1))
            if c == 0:
                out = torch.empty(N, n_off, 3)
            out[:, :, c] = got.reshape(N, n_off)
    t_fast = time.perf_counter() - t0
    print(f"  one-table gather            {t_fast * 1e3:7.1f} ms  -> {t_fast / N * 1e6:.2f} us/px")
    with torch.no_grad():
        ref = D.sample_exact(pyr, ys, xs, H, W, "circular", torch.full((N,), 0.5))
    # ref is [hint(3), then offsets in order]; compare the offset part only
    print(f"  equal to reference: {torch.equal(ref[:, 3:].reshape(N, n_off, 3).contiguous(), out)}")
    print(f"  speedup on the gather: {t_all / t_fast:.2f}x")
