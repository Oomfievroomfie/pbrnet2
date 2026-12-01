"""Minimal tinygrad op: does this backend work under the current sandbox?

Prints the device, then does one add, one matmul (which forces a kernel compile) and one .numpy().
Any sandbox denial shows up as a WinError 5 / PermissionError before the result line.
"""
import sys

import numpy as np
from tinygrad import Device, Tensor

print(f"device={Device.DEFAULT}", flush=True)
a = Tensor([[1.0, 2.0], [3.0, 4.0]])
b = Tensor([[1.0, 0.0], [0.0, 1.0]])
print("  add     ", (a + a).numpy().tolist(), flush=True)
print("  matmul  ", (a @ b).numpy().tolist(), flush=True)
big = Tensor(np.ones((256, 256), dtype=np.float32))
print(f"  gemm sum {float((big @ big).sum().item()):.1f}", flush=True)
