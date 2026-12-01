"""Does ManualAdam reproduce torch's Adam on one step? Gradient passed in directly.

Element 3 is deliberately eps-sensitive (|g| = 3e-9): folding only lr/bc1 into the step scalar and leaving
eps outside the sqrt(1-bc2) scaling makes that element take a ~0 step where torch takes a full -lr one.
"""
import sys
from pathlib import Path

import numpy as np
import torch
from tinygrad import Tensor

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "work"))
from tg_train import ManualAdam  # noqa: E402

g_np = np.array([[0.01, -0.02, 3e-9]], dtype=np.float32)
w0 = np.array([[0.5, 0.5, 0.5]], dtype=np.float32)

tw = torch.nn.Parameter(torch.from_numpy(w0.copy()))
tw.grad = torch.from_numpy(g_np.copy())
torch.optim.Adam([tw], lr=3e-3).step()
print(f"torch    delta {tw.detach().numpy().reshape(-1) - w0.reshape(-1)}")

p = Tensor(w0.copy())
opt = ManualAdam([p])
p.grad = Tensor(g_np.copy())
step = opt.step_size(3e-3)
opt.apply(Tensor(step), clip=0.0)
print(f"tinygrad delta {p.numpy().reshape(-1) - w0.reshape(-1)}   (step {step})")
