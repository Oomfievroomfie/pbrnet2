"""Can the CL path reach the card's throughput at all? fp32 vs fp16, no autotuning."""
import time

import numpy as np
from tinygrad import Device, Tensor, dtypes


def bench(dtype, n=2048, reps=3):
    rng = np.random.default_rng(0)
    host_a = rng.random((n, n), dtype=np.float32)
    host_b = rng.random((n, n), dtype=np.float32)
    a = Tensor(host_a.astype(np.float16 if dtype == dtypes.float16 else np.float32)).realize()
    b = Tensor(host_b.astype(np.float16 if dtype == dtypes.float16 else np.float32)).realize()
    times = []
    for r in range(reps):
        t0 = time.perf_counter()
        c = (a @ b).realize()
        c[3, 7].item()
        times.append(time.perf_counter() - t0)
    med = sorted(times)[len(times) // 2]
    print(f"  {n}^3 {str(dtype):20s} {med * 1e3:7.2f} ms  {2 * n ** 3 / med / 1e12:5.2f} TFLOP/s")


print(f"tinygrad device = {Device.DEFAULT}, {Device[Device.DEFAULT].device}")
bench(dtypes.float32)
bench(dtypes.float16)
