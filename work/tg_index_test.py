"""Which gather forms work in tinygrad CL, for the dihedral permutation of the sample block?"""
import numpy as np
from tinygrad import Device, Tensor

print(f"device {Device.DEFAULT}")
B, N = 8, 669
host = np.arange(B * N, dtype=np.float32).reshape(B, N)
x = Tensor(host).realize()
perm = np.random.default_rng(0).permutation(N).astype(np.int32)
pi = Tensor(perm).realize()
want = host[:, perm]

for name, fn in [
    ("x[:, pi]", lambda: x[:, pi]),
    ("gather along 1", lambda: x.gather(1, Tensor(perm[None, :].repeat(B, 0).copy()).realize())),
    ("expand+reshape trick", lambda: (x.reshape(B * N).reshape(B, N)[:, pi])),
]:
    try:
        got = fn().numpy()
        print(f"  {name:22s} ok, max|err| vs numpy {np.abs(got - want).max():.2e}")
    except Exception as e:                                   # noqa: BLE001
        print(f"  {name:22s} FAILED: {type(e).__name__}: {str(e)[:120]}")

# and a 3-D version, which is the shape the samples actually have
h3 = np.arange(B * 223 * 3, dtype=np.float32).reshape(B, 223, 3)
x3 = Tensor(h3).realize()
p223 = np.random.default_rng(1).permutation(223).astype(np.int32)
try:
    got = x3[:, Tensor(p223).realize(), :].numpy()
    print(f"  3-D x[:, p, :]         ok, max|err| {np.abs(got - h3[:, p223, :]).max():.2e}")
except Exception as e:                                       # noqa: BLE001
    print(f"  3-D x[:, p, :]         FAILED: {type(e).__name__}: {str(e)[:120]}")
