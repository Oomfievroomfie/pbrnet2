"""Verify sample_exact_fast is bit-identical and measure it against the current assembly."""
import sys
import time

import torch

sys.path.insert(0, ".")
from pbrnet import descriptor as D

torch.set_num_threads(6)

print("equality over shapes, modes and block sizes")
for (H, W) in ((1024, 1024), (567, 688), (97, 103), (33, 64), (8, 8)):
    for mode in ("circular", "replicate"):
        img = torch.rand(1, 3, H, W)
        pyr = D.build_pyramid(D.extend_img(img, mode), mode)
        for rows in (1, 3, 16, 64):
            rows = min(rows, H)
            N = rows * W
            ys = torch.arange(0, rows).repeat_interleave(W)
            xs = torch.arange(0, W).repeat(rows)
            hint = torch.rand(N)
            a = D.sample_exact_rowwise(pyr, ys, xs, H, W, mode, hint)
            b = D.sample_exact(pyr, ys, xs, H, W, mode, hint)
            assert torch.equal(a, b), (H, W, mode, rows, float((a - b).abs().max()))
print("  all bit-identical\n")

H = W = 1024
img = torch.rand(1, 3, H, W)
pyr = D.build_pyramid(D.extend_img(img, "circular"), "circular")
print(f"{'rows':>5s}{'current':>12s}{'fast':>12s}{'speedup':>9s}")
for rows in (4, 8, 16, 24, 32, 48, 64, 128, 192):
    N = rows * W
    ys = torch.arange(0, rows).repeat_interleave(W)
    xs = torch.arange(0, W).repeat(rows)
    hint = torch.full((N,), 0.5)
    ta = tb = 1e9
    for _ in range(3):
        t0 = time.perf_counter()
        with torch.no_grad():
            D.sample_exact_rowwise(pyr, ys, xs, H, W, "circular", hint)
        ta = min(ta, time.perf_counter() - t0)
        t0 = time.perf_counter()
        with torch.no_grad():
            D.sample_exact(pyr, ys, xs, H, W, "circular", hint)
        tb = min(tb, time.perf_counter() - t0)
    print(f"{rows:5d}{ta / N * 1e6:9.2f} us/px{tb / N * 1e6:9.2f} us/px{ta / tb:8.2f}x")
