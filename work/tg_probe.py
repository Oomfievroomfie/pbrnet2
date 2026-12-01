"""Report which tinygrad backend this machine can actually use, and how fast its matmul is.

Run as:  python work/tg_probe.py            (uses whatever backend env the caller set)
Prints the device name, a 512x512 matmul correctness check against numpy, and GFLOPS.
"""
import time

import numpy as np

from tinygrad import Device, Tensor


def main():
    print(f"  device: {Device.DEFAULT}", end="")
    try:
        devices = Device.get_available_devices() if hasattr(Device, "get_available_devices") else None
        if devices:
            print(f"  available: {devices}", end="")
    except Exception as e:                                  # noqa: BLE001
        print(f"  (enumeration failed: {e})", end="")
    n = 512
    a = np.random.default_rng(0).random((n, n), dtype=np.float32)
    b = np.random.default_rng(1).random((n, n), dtype=np.float32)
    ta, tb = Tensor(a), Tensor(b)
    t0 = time.perf_counter()
    c = (ta @ tb).realize()
    t_first = time.perf_counter() - t0
    torch_ms = None
    try:
        import torch
        x = torch.from_numpy(a)
        y = torch.from_numpy(b)
        torch.set_num_threads(6)
        torch.mm(x, y)                                     # warm up
        t0 = time.perf_counter()
        for _ in range(3):
            z = torch.mm(x, y)
        torch_ms = (time.perf_counter() - t0) / 3
        ref = z.numpy()
    except Exception:                                      # noqa: BLE001
        ref = a @ b
    got = c.numpy()
    err = float(np.abs(got - ref).max())
    flops = 2 * n ** 3
    t0 = time.perf_counter()
    reps = 5
    for _ in range(reps):
        (ta @ tb).realize()
    t = (time.perf_counter() - t0) / reps
    print(f"  first {t_first * 1e3:7.1f} ms   then {t * 1e3:7.1f} ms   "
          f"{flops / t / 1e9:6.1f} GFLOP/s   max|err| {err:.2e}", end="")
    if torch_ms:
        print(f"   (torch CPU {torch_ms * 1e3:6.1f} ms, {flops / torch_ms / 1e9:6.1f} GFLOP/s)")
    else:
        print()


if __name__ == "__main__":
    main()
