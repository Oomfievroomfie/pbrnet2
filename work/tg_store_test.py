"""Do in-place stores replay inside TinyJit? This decides how the optimizer must be wrapped."""
import numpy as np
from tinygrad import Device, Tensor, TinyJit

print(f"device {Device.DEFAULT}")

w = Tensor([1.0]).realize()


@TinyJit
def bump():
    w.assign(w + 1.0)
    return w.sum()


for _ in range(4):
    v = bump().realize()
print(f"  assign inside jit, returned value depends on w: w={float(w.item()):.1f} (want 5.0)")

w2 = Tensor([1.0]).realize()


@TinyJit
def bump_sideonly():
    w2.assign(w2 + 1.0)
    return Tensor([0.0])


for _ in range(4):
    bump_sideonly().realize()
print(f"  assign inside jit, return unrelated:            w={float(w2.item()):.1f} (want 5.0)")

# the shape a trainer uses: loss -> backward -> opt.step()
from tinygrad.nn.optim import Adam
from tinygrad.helpers import Context

p = Tensor([1.0]).realize()
opt = Adam([p], lr=0.1)


@TinyJit
def train_step():
    loss = (p * p).sum()
    opt.zero_grad()
    loss.backward()
    opt.step()
    return loss


with Context(TRAINING=1):
    for _ in range(5):
        v = train_step().realize()
print(f"  adam inside jit, loss returned:  p={float(p.item()):+.6f} (want < 1.0, moving toward 0)")
