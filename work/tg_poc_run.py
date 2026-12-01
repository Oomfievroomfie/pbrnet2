"""tinygrad side of the GPU PoC: the same model, the same batch, TinyJit-timed on the CL backend.

Reads look/newtest/poc_data.npz written by work/tg_poc_data.py. No torch needed.
"""
import time
from pathlib import Path

import numpy as np
from tinygrad import Device, Tensor, TinyJit
from tinygrad.helpers import Context
from tinygrad.nn.optim import Adam

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "look" / "newtest" / "poc_data.npz"
REPS = 10


def main():
    z = np.load(DATA)
    xn, yn, ref = z["x"], z["y"], z["ref"]
    sd = {k.replace("__", "."): z[k] for k in z.files
          if k not in ("x", "y", "ref", "gate", "base", "gin", "g2out")}

    def lin(pfx):
        return Tensor(sd[pfx + ".weight"].T.copy()), Tensor(sd[pfx + ".bias"])

    trunk = [lin(f"trunk.{i}") for i in (0, 2, 4, 6)]
    outw, outb = lin("out")
    g1w, g1b = lin("g1")
    g2w, g2b = lin("g2")
    c1 = Tensor(sd["c1.weight"].copy())
    c2 = Tensor(sd["c2.weight"].copy())
    bns = [tuple(Tensor(sd[f"{k}.{f}"].reshape(-1)) for f in
                 ("weight", "bias", "running_mean", "running_var")) for k in ("b1", "b2")]
    sh = {k: Tensor(sd[f"sh_{k}"].copy()) for k in ("mu", "sd", "zmu", "w0", "b0", "w1", "b1", "w2", "b2")}
    SHIFT = -0.5

    def bn(x, p, eps=1e-5):
        w, b, m, v = p
        return (x - m.reshape(1, -1, 1, 1)) / ((v.reshape(1, -1, 1, 1) + eps) ** 0.5) \
            * w.reshape(1, -1, 1, 1) + b.reshape(1, -1, 1, 1)

    def local(desc):
        g9 = desc[:, 3:3 + 243].reshape(-1, 81, 3).permute(0, 2, 1).reshape(-1, 3, 9, 9)
        h1 = bn(g9.conv2d(c1, padding=0), bns[0]).relu()
        h2 = bn(h1.conv2d(c2, padding=0), bns[1]).relu()
        c1c, c2c = h1[:, :, 3, 3], h2[:, :, 2, 2]
        tex = (h1 - c1c.reshape(-1, c1c.shape[1], 1, 1)).abs().mean(axis=(2, 3))
        return c1c.cat(c2c, tex, h1.mean(axis=(2, 3)), dim=1)

    def head9(g):
        zz = (g - sh["mu"]) / sh["sd"]
        zz = (zz @ sh["w0"].T + sh["b0"]).tanh()
        zz = (zz @ sh["w1"].T + sh["b1"]).tanh()
        zz = zz @ sh["w2"].T + sh["b2"] + sh["zmu"]
        return zz[:, 0:3].sigmoid().cat(zz[:, 3:9].exp(), dim=1)

    def forward(x):
        desc, chroma, g = x[:, :672].clone(), x[:, 672:699], x[:, 699:753]
        s9 = head9(g)
        h = desc.cat(chroma, local(desc), s9, g, dim=1)
        for i, (w, b) in enumerate(trunk):
            h = (h @ w + b).leaky_relu(0.1)
        # the head does NOT clamp; PyTorch's predict clamps the product with the gate afterwards
        base = (h @ outw + outb).sigmoid() * 1.2 - 0.1
        hint = x[:, 0:1]
        learned = (((g.cat(hint, s9, dim=1) @ g1w + g1b).relu() @ g2w + g2b + SHIFT).sigmoid())
        t = (hint * 2 - 1).abs().clip(0, 1)
        level = learned * (1 - t) + hint * t
        return base[:, 0:2].clip(0, 1).cat((base[:, 2:3] * level).clip(0, 1), dim=1)

    x = Tensor(xn)
    y = Tensor(yn)
    gotf = forward(x)
    got = gotf.numpy()
    print(f"torch: gate mean {z['gate'].mean():.4f}  pre-gate metal mean {z['base'][:, 2].mean():.4f}")
    # the gate value this port computes, for comparison with PyTorch's
    g_ = x[:, 699:753]
    s9_ = head9(g_)
    gin_ = g_.cat(x[:, 0:1], s9_, dim=1)
    zh_ = (gin_ @ g1w + g1b).relu()
    g2_ = zh_ @ g2w + g2b
    lvl = (g2_ + SHIFT).sigmoid()
    gin_np = gin_.numpy()
    print(f"tinygrad: gate input {gin_np.shape} max|diff| vs torch "
          f"{np.abs(gin_np - z['gin']).max():.2e}   zh mean {float(zh_.mean().item()):.4f}   "
          f"g2out mean {float(g2_.mean().item()):.4f}")
    print(f"tinygrad gate mean {float(lvl.mean().item()):.4f}   "
          f"shift {SHIFT}")
    print(f"{Device.DEFAULT}: batch {xn.shape}  max|diff| vs PyTorch forward "
          f"{np.abs(got - ref).max():.2e}")
    for c, name in enumerate(("rough", "ao", "metal")):
        print(f"  {name:6s} mean {got[:, c].mean():.4f} (torch {ref[:, c].mean():.4f})   "
              f"max|diff| {np.abs(got[:, c] - ref[:, c]).max():.2e}")

    params = []
    for w, b in [*trunk, (outw, outb), (g1w, g1b), (g2w, g2b)]:
        params += [w, b]
    opt = Adam(params, lr=3e-3)

    def train_step(x, y):
        o = forward(x)
        d = (o - y).abs()
        near = (d < 0.1).float()
        far = (d >= 0.1).float()
        loss = (near * 5.0 * d * d + far * (d - 0.05)).mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
        return loss

    jit = TinyJit(train_step)

    def call():
        with Context(TRAINING=1):
            return jit(x, y).realize()

    for _ in range(3):
        call()
    t0 = time.perf_counter()
    for _ in range(REPS):
        last = call()
    dt = (time.perf_counter() - t0) / REPS
    print(f"tinygrad TinyJit step (fwd+bwd+Adam, {len(xn)} rows): {dt * 1e3:.1f} ms  "
          f"loss {last.item():.4f}")
    print("torch CPU: 13.2 ms fwd+bwd+opt, 10.8 ms batch, 23.9 ms/step total")


if __name__ == "__main__":
    main()
