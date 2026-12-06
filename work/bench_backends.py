"""Training-step benchmark for the BlockUNet on this machine's three backends.

    work\\.venv\\Scripts\\python.exe work\\bench_backends.py --backend cpu
    work\\.venv\\Scripts\\python.exe work\\bench_backends.py --backend vulkan
    DEV=CL PARALLEL=0 XDG_CACHE_HOME=<repo>\\.tgc \\
        work\\.venv\\Scripts\\python.exe work\\bench_backends.py --backend tinygrad

Each backend must run in its own process: torchvulkan and CPU autograd in one process trip a
PyTorch internal assert on the ready-queue index, and tinygrad needs its own device env.
The tinygrad path is the same op sequence written directly in tinygrad (batch-stat BatchNorm,
no running statistics) and wrapped in TinyJit; the torch paths use the real `pbrnet.models`
model including its running-statistic BatchNorm in train mode.
"""
from __future__ import annotations

import argparse
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def torch_bench(backend: str, crop: int, bs: int, iters: int):
    sys.path.insert(0, str(ROOT / "work"))
    import torch
    from pbrnet import models as M

    device = "cpu" if backend == "cpu" else "vulkan"
    if backend == "vulkan":
        import torchvulkan  # noqa: F401  registers the backend
    torch.manual_seed(0)
    model = M.build("blockunet").to(device)
    model.train()
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    x = torch.rand(bs, 3, crop, crop, device=device)
    y = torch.rand(bs, 3, crop - 240, crop - 240, device=device)
    for it in range(iters + 1):
        if it == 1:
            t0 = time.perf_counter()
        opt.zero_grad(set_to_none=True)
        loss = (model(x) - y).square().mean()
        loss.backward()
        opt.step()
    dt = (time.perf_counter() - t0) / iters
    print(f"backend={backend:8s} device={device:6s} crop={crop} bs={bs}: "
          f"{dt * 1000:7.1f} ms/step  {bs * crop * crop / dt / 1e6:6.2f} M input px/s  "
          f"loss={balance(loss)}")


def balance(loss):
    try:
        return f"{float(loss):.4f}"
    except Exception:
        return "?"


CH = (18, 26, 34, 42, 50, 50)
CONVS = [
    ("stem", 3, CH[0], 3, 1, 1),
    ("down1", CH[0], CH[1], 3, 2, 1), ("e1", CH[1], CH[1], 3, 1, 1),
    ("down2", CH[1], CH[2], 3, 2, 1), ("e2", CH[2], CH[2], 3, 1, 1),
    ("down3", CH[2], CH[3], 3, 2, 1), ("e3", CH[3], CH[3], 3, 1, 1),
    ("down4", CH[3], CH[4], 3, 2, 1), ("e4", CH[4], CH[4], 3, 1, 1),
    ("down5", CH[4], CH[5], 3, 2, 1),
    ("f4", CH[5] + CH[4], CH[4], 1, 1, 0), ("d4", CH[4], CH[4], 3, 1, 1),
    ("f3", CH[4] + CH[3], CH[3], 1, 1, 0), ("d3", CH[3], CH[3], 3, 1, 1),
    ("f2", CH[3] + CH[2], CH[2], 1, 1, 0),
    ("f1", CH[2] + CH[1], CH[1], 1, 1, 0), ("d1", CH[1], CH[1], 3, 1, 1),
    ("f0", 2 * CH[0], CH[0], 1, 1, 0), ("d0", CH[0], CH[0], 3, 1, 1),
    ("head", CH[0], 3, 1, 1, 0),
]
UP0 = ("up0", CH[1], CH[0])          # transposed 4x4, stride 2, padding 1
SPECS = [(n, (co, ci, k, k)) for n, ci, co, k, s, p in CONVS] + [(UP0[0], (UP0[1], UP0[2], 4, 4))]
BN_SPECS = [(f"bn.{n}", (co,)) for n, ci, co, k, s, p in CONVS if n != "head"] + [("bn.up0", (CH[0],))]


def tinygrad_bench(crop: int, bs: int, iters: int):
    os.environ.setdefault("DEV", "CL")
    os.environ.setdefault("PARALLEL", "0")
    os.environ.setdefault("XDG_CACHE_HOME", str(ROOT / ".tgc"))
    import numpy as np
    from tinygrad import Context, Device, Tensor, TinyJit

    assert Device.DEFAULT == "CL", f"tinygrad is on {Device.DEFAULT}, not the GPU"

    specs = SPECS
    conv_lens = [int(np.prod(sh)) for _, sh in specs]
    bn_lens = [int(np.prod(sh)) for _, sh in BN_SPECS]
    lens = conv_lens + bn_lens + bn_lens

    def net(x, W, G, B):
        def cv(x, name, stride=1, pad=1):
            y = x.conv2d(W[name], stride=stride, padding=pad)
            mu = y.mean(axis=(0, 2, 3), keepdim=True)
            var = y.var(axis=(0, 2, 3), keepdim=True)
            y = (y - mu) / (var + 1e-5).sqrt() * G["bn." + name].reshape(1, -1, 1, 1) \
                + B["bn." + name].reshape(1, -1, 1, 1)
            return y.relu()

        h0 = cv(x, "stem")
        h1 = cv(cv(h0, "down1", stride=2), "e1")
        h2 = cv(cv(h1, "down2", stride=2), "e2")
        h3 = cv(cv(h2, "down3", stride=2), "e3")
        h4 = cv(cv(h3, "down4", stride=2), "e4")
        u = cv(h4, "down5", stride=2)
        u = u.interpolate((crop // 16, crop // 16), mode="linear", align_corners=False)
        u = cv(cv(u.cat(h4, dim=1), "f4", pad=0), "d4")
        u = u.interpolate((crop // 8, crop // 8), mode="linear", align_corners=False)
        u = cv(cv(u.cat(h3, dim=1), "f3", pad=0), "d3")
        u = u.interpolate((crop // 4, crop // 4), mode="linear", align_corners=False)
        u = cv(u.cat(h2, dim=1), "f2", pad=0)
        u = u.interpolate((crop // 2, crop // 2), mode="linear", align_corners=False)
        u = cv(cv(u.cat(h1, dim=1), "f1", pad=0), "d1")
        u = u.conv_transpose2d(W["up0"], stride=2, padding=1)
        mu = u.mean(axis=(0, 2, 3), keepdim=True)
        var = u.var(axis=(0, 2, 3), keepdim=True)
        u = ((u - mu) / (var + 1e-5).sqrt() * G["bn.up0"].reshape(1, -1, 1, 1)
             + B["bn.up0"].reshape(1, -1, 1, 1)).relu()
        u = cv(cv(u.cat(h0, dim=1), "f0", pad=0), "d0")
        return u.conv2d(W["head"], padding=0)[:, :, 136 : crop - 104, 136 : crop - 104]

    offs = [0]
    for n in lens:
        offs.append(offs[-1] + n)
    shapes = [sh for _, sh in specs] + [sh for _, sh in BN_SPECS] + [sh for _, sh in BN_SPECS]
    names = [n for n, _ in specs]
    bn_names = [n for n, _ in BN_SPECS]

    def unpack(f):
        return [f[offs[i]: offs[i + 1]].reshape(*shapes[i]) for i in range(len(shapes))]

    B, S = bs, crop
    rng = np.random.default_rng(0)
    x = Tensor(rng.random((B, 3, S, S), dtype=np.float32)).realize()
    y = Tensor(rng.random((B, 3, S - 240, S - 240), dtype=np.float32)).realize()
    W0 = Tensor(np.concatenate([rng.standard_normal(n).astype(np.float32) * 0.1 for n in lens])).realize()
    M0 = Tensor(np.zeros(W0.shape, np.float32)).realize()
    V0 = Tensor(np.zeros(W0.shape, np.float32)).realize()
    lr = Tensor(np.array([1e-3], np.float32)).realize()
    b1, b2, eps = 0.9, 0.999, 1e-8

    def step(x, y, lr, wf, mf, vf):
        P = unpack(wf)
        W = {k: P[i] for i, k in enumerate(names)}
        G = {k: P[len(names) + i] for i, k in enumerate(bn_names)}
        Bb = {k: P[len(names) + len(bn_names) + i] for i, k in enumerate(bn_names)}
        loss = (net(x, W, G, Bb) - y).square().mean()
        allp = list(W.values()) + list(G.values()) + list(Bb.values())
        for p in allp:
            p.grad = None
        loss.backward()
        W2, M2, V2 = [], [], []
        for p, m, v in zip(allp, unpack(mf), unpack(vf)):
            g = p.grad
            g = p * 0 if g is None else g
            m = m * b1 + g * (1 - b1)
            v = v * b2 + (g * g) * (1 - b2)
            W2.append(p - lr * m / (v.sqrt() + eps))
            M2.append(m)
            V2.append(v)
        pack = lambda ts: Tensor.cat(*[t.flatten() for t in ts])  # noqa: E731
        return loss, pack(W2), pack(M2), pack(V2)

    jit = TinyJit(step)
    with Context(TRAINING=1):
        for _ in range(3):
            Tensor.realize(*jit(x, y, lr, W0, M0, V0))
        t0 = time.perf_counter()
        for _ in range(iters):
            res = jit(x, y, lr, W0, M0, V0)
            Tensor.realize(*res)
        dt = (time.perf_counter() - t0) / iters
    print(f"backend=tinygrad device=CL crop={crop} bs={bs}: {dt * 1000:7.1f} ms/step  "
          f"{bs * crop * crop / dt / 1e6:6.2f} M input px/s  loss={float(res[0].numpy()):.4f}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--backend", choices=["cpu", "vulkan", "tinygrad"], required=True)
    ap.add_argument("--crop", type=int, default=320)
    ap.add_argument("--bs", type=int, default=4)
    ap.add_argument("--iters", type=int, default=5)
    a = ap.parse_args()
    if a.backend == "tinygrad":
        tinygrad_bench(a.crop, a.bs, a.iters)
    else:
        torch_bench(a.backend, a.crop, a.bs, a.iters)
