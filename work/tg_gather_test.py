"""Can the pool live on the GPU and be gathered there? That decides whether batch building can move.

903 MB of fp16 rows on a 16 GB card; the question is whether tinygrad CL supports a gather by a device
index tensor at a useful speed.
"""
import time

import numpy as np
from tinygrad import Device, Tensor

print(f"device {Device.DEFAULT}")
rows, cols = 672000, 672
t0 = time.perf_counter()
pool = Tensor(np.zeros((rows, cols), dtype=np.float16)).realize()
print(f"  allocated ({rows}, {cols}) fp16 = {rows * cols * 2 / 1e6:.0f} MB in "
      f"{time.perf_counter() - t0:.2f} s")

idx_np = np.sort(np.random.default_rng(0).integers(0, rows, 1024)).astype(np.int32)
idx = Tensor(idx_np).realize()
t0 = time.perf_counter()
try:
    g = pool[idx].realize()
    out = g.numpy()
    print(f"  gather 1024 rows by device index: {time.perf_counter() - t0:.3f} s, "
          f"shape {out.shape} {out.dtype}")
except Exception as e:                                   # noqa: BLE001
    print(f"  gather failed: {type(e).__name__}: {e}")

# a second gather, to see steady-state cost
t0 = time.perf_counter()
for _ in range(5):
    g = pool[idx].realize()
print(f"  steady-state gather: {(time.perf_counter() - t0) / 5 * 1e3:.2f} ms per 1024-row gather")
