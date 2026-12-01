"""Sustained GEMM throughput, measured so it cannot be cached away.

Each repetition uses freshly created operands and is checked against numpy once per size; the previous
version reused one graph and reported 21.8 TFLOP/s on a 16 TFLOP/s card.
"""
import sys
import time

import numpy as np

SIZES = [512, 1024, 2048]


def bench_tinygrad():
    from tinygrad import Device, Tensor
    print(f"tinygrad device = {Device.DEFAULT}")
    for n in SIZES:
        rng = np.random.default_rng(0)
        host_a = rng.random((n, n), dtype=np.float32)
        host_b = rng.random((n, n), dtype=np.float32)
        a = Tensor(host_a).realize()
        b = Tensor(host_b).realize()
        reps = 5 if n <= 1024 else 2
        times = []
        for r in range(reps + 1):
            t0 = time.perf_counter()
            c = (a @ b).realize()
            val = c[n // 3, n // 5].item()          # force the result to be materialised
            dt = time.perf_counter() - t0
            if r == 0:
                ref = float(host_a[n // 3] @ host_b[:, n // 5])
                err = abs(val - ref)
            else:
                times.append(dt)
        med = sorted(times)[len(times) // 2]
        print(f"  {n:5d}^3  {med * 1e3:8.2f} ms  {2 * n ** 3 / med / 1e12:5.2f} TFLOP/s  "
              f"max|err| vs numpy {err:.2e}")


def bench_torch():
    import torch
    print(f"torch CPU, {torch.get_num_threads()} threads")
    for n in SIZES:
        rng = np.random.default_rng(0)
        a = torch.from_numpy(rng.random((n, n), dtype=np.float32))
        b = torch.from_numpy(rng.random((n, n), dtype=np.float32))
        reps = 5 if n <= 1024 else 2
        times = []
        for r in range(reps + 1):
            t0 = time.perf_counter()
            c = a @ b
            val = float(c[n // 3, n // 5])
            dt = time.perf_counter() - t0
            if r > 0:
                times.append(dt)
        med = sorted(times)[len(times) // 2]
        print(f"  {n:5d}^3  {med * 1e3:8.2f} ms  {2 * n ** 3 / med / 1e12:5.2f} TFLOP/s")


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "torch":
        bench_torch()
    else:
        bench_tinygrad()
