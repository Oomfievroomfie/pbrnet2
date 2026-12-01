"""What would a device-side batch builder cost? Gather + tint/gain/gamma + chroma, jitted.

The pool, the tint/gain parameters and the index all live on the device; TinyJit replays the graph, so
there is no per-batch host sync. Everything is summed into the returned scalar so nothing is dead-code
eliminated.
"""
import sys
import time

import numpy as np
from tinygrad import Device, Tensor, TinyJit, dtypes

B = 1024
ROWS = 672000
IDX = np.sort(np.random.default_rng(0).integers(0, ROWS, B)).astype(np.int32)


def main():
    print(f"device {Device.DEFAULT}, batch {B}")
    rng = np.random.default_rng(0)
    pool_host = (rng.random((ROWS, 672)) * 0.5).astype(np.float16) if False else None
    # allocate zeros: the arithmetic is what is being timed, not the content
    # 0.5 everywhere rather than zeros, so nothing can be folded away as a zero-tensor shortcut
    pool = (Tensor.ones((ROWS, 672), dtype=dtypes.float16) * 0.5).realize()
    idx = Tensor(IDX).realize()
    tint = Tensor(np.ones((B, 1, 3), dtype=np.float32)).realize()
    gain = Tensor(np.ones((B, 1, 1), dtype=np.float32)).realize()
    gam = Tensor(np.ones((B, 1, 1), dtype=np.float32)).realize()

    @TinyJit
    def build(idx, tint, gain, gam):
        g = pool[idx].float()                                  # (B, 672)
        hint = g[:, :3]
        rgb = g[:, 3:].reshape(B, 223, 3)
        rgb = rgb * tint * gain
        rgb = rgb.clip(0, None) ** gam
        c = rgb.reshape(B, 223, 3)[:, :9, :]                   # stand-in for the 9 octave centres
        chroma = (c.max(axis=2) - c.min(axis=2)).cat(
            c[:, :, 0] - c[:, :, 2], c[:, :, 1] - c[:, :, 2], dim=1)
        return (rgb.sum() + hint.sum() + chroma.sum())

    for _ in range(3):
        build(idx, tint, gain, gam).realize()
    n = 20
    t0 = time.perf_counter()
    for _ in range(n):
        last = build(idx, tint, gain, gam).realize()
    dt = (time.perf_counter() - t0) / n
    print(f"  jitted device batch (gather+tint+gain+gamma+chroma): {dt * 1e3:.2f} ms   "
          f"sum {last.item():.1f}")
    print(f"  numpy batch construction for comparison: 10.8 ms")


if __name__ == "__main__":
    main()
