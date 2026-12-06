"""Checks for the BlockUNet: block contract, parameter balance, receptive field, boundaries.

Run:  work\\.venv\\Scripts\\python.exe work\\check_blockunet.py

What "241x241 receptive field" means here
-----------------------------------------
The nominal figure is 241: five stride-2 downsamplings, five stride-2 upsamplings and the 3x3
convs in this layout add up to 240 px of support.  The *measured* support of one output pixel is
not one fixed window, because a stride-2 network has a 16-pixel grid phase: the support is 241 +-
one coarse step depending on where the output sits in that phase.  That is a property of every
strided U-Net, and the existing conv candidates in this repo have the same 16-pixel period; the
test below measures it rather than pretending otherwise.  What the block contract guarantees is
the *anchor*: output (i,j) is the prediction for input (120+i, 120+j), which is what the delta
test below checks, and the emitted window is the 16x16 centre of a 256 block.
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "work"))

from pbrnet import models as M
from pbrnet import infer as INF

torch.set_num_threads(6)


def linearise():
    """No ReLU: the support of a linear network is the architecture's support, not a dead path."""
    F.relu = lambda x, inplace=False: x
    torch.nn.functional.relu = F.relu


def params_per_module(model):
    rows = []
    for name, mod in model.named_modules():
        n = sum(p.numel() for p in mod.parameters(recurse=False))
        if n:
            rows.append((n, name))
    rows.sort(reverse=True)
    return rows


def bbox(g):
    nz = g.abs().sum(0) > 0
    ys, xs = torch.nonzero(nz, as_tuple=True)
    return int(ys.min()), int(ys.max()), int(xs.min()), int(xs.max())


def main():
    m = M.build("blockunet")
    m.eval()
    print(f"BlockUNet: {m.n_params:,} parameters, channels {m.ch}")

    rows = params_per_module(m)
    total = m.n_params
    print("\nlargest tensors (share of the model):")
    for n, name in rows[:8]:
        print(f"  {100 * n / total:5.1f} %  {n:6,d}  {name}")
    print(f"  largest single tensor is {100 * rows[0][0] / total:.1f} % of the model")

    print("\nshape contract (output side = input side - 240):")
    for s in (241, 256, 300, 320, 512):
        with torch.no_grad():
            y = m(torch.rand(1, 3, s, s))
        assert y.shape[-2:] == (s - 240, s - 240), (s, y.shape)
        print(f"  {s:4d} -> {y.shape[-1]:3d}   ok")
    with torch.no_grad():
        y = m(torch.rand(1, 3, 256, 260))
    assert y.shape[-2:] == (16, 20), y.shape
    print("  256x260 -> 16x20   ok (rectangular)")

    # ---------------------------------------------------------------- anchoring
    torch.manual_seed(0)
    linearise()
    m = M.build("blockunet")
    m.eval()
    N = 512
    x = torch.zeros(1, 3, N, N)
    with torch.no_grad():
        base = m(x)
        print("\ndelta anchoring (response centroid, output index = input pixel - 136):")
        for p in (200, 256, 300):
            x2 = x.clone()
            x2[0, :, p, p] = 1.0
            d = (m(x2) - base).abs().sum(1)[0]
            yy = torch.arange(d.shape[0]).float()
            cy = float((d.sum(1) * yy).sum() / d.sum())
            print(f"  delta at {p:3d}: centroid {cy:7.2f}  (expected {p - 136:7.2f})")
            assert abs(cy - (p - 136)) < 1.0, (p, cy)

    # ---------------------------------------------------------------- measured support
    print("\nmeasured support of one interior output pixel (linear network):")
    N = 384
    x = torch.rand(1, 3, N, N, requires_grad=True)
    y = m(x)
    for i, j in ((60, 60), (61, 60), (72, 72)):
        g, = torch.autograd.grad(y[0, :, i, j].sum(), x, retain_graph=True)
        y0, y1, x0, x1 = bbox(g[0])
        print(f"  output ({i:2d},{j:2d}) -> input [{y0:3d},{y1:3d}]x[{x0:3d},{x1:3d}], "
              f"width {y1 - y0 + 1}, centre {((y0 + y1) / 2):.1f}")

    # ---------------------------------------------------------------- period
    print("\ntranslation period (linear network, circular domain):")
    N = 512
    x = torch.rand(1, 3, N, N)
    with torch.no_grad():
        y = m(x)
        H = y.shape[-1]
        for sy, sx in ((1, 0), (16, 0), (32, 0), (0, 16)):
            ys = m(torch.roll(x, shifts=(sy, sx), dims=(-2, -1)))
            a = ys[:, :, sy:, sx:][:, :, : H - sy, : H - sx] if sy < H and sx < H else None
            b = y[:, :, : H - sy, : H - sx]
            print(f"  shift ({sy:2d},{sx:2d}): max |difference| {(a - b).abs().max().item():.2e}")

    # ---------------------------------------------------------------- region / tiling
    print("\nregion extraction and tiling (real network, both boundary modes):")
    m = M.build("blockunet")
    m.eval()
    img = torch.rand(3, 300, 340)
    for mode in ("circular", "replicate"):
        whole = INF.full_map(m, img, mode=mode, tile=0)
        tiled = INF.full_map(m, img, mode=mode, tile=96)
        print(f"  {mode:9s} whole vs tile=96 : max |difference| {(whole - tiled).abs().max().item():.2e}")
        assert whole.shape == img.shape

    # a 128x128 region needs a 368x368 canvas; check that the result equals the centre of a
    # whole-image pass on a large enough circular image
    big = torch.rand(3, 512, 512)
    with torch.no_grad():
        region = INF.predict_region(m, big, 100, 100, 128, "circular")
        full = INF.full_map(m, big, mode="circular", tile=0)
    print(f"  region vs whole-image centre : max |difference| "
          f"{(region - full[:, 100:228, 100:228]).abs().max().item():.2e}")

    # ---------------------------------------------------------------- timing
    print("\ntiming (CPU, 6 threads):")
    for n, reps in ((256, 5), (512, 3)):
        x = torch.rand(1, 3, n, n)
        with torch.no_grad():
            m(x)
            t0 = time.perf_counter()
            for _ in range(reps):
                m(x)
            dt = (time.perf_counter() - t0) / reps
        print(f"  forward {n}x{n} -> {n - 240}x{n - 240}: {dt * 1000:.0f} ms")
    m.eval()
    with torch.no_grad():
        t0 = time.perf_counter()
        INF.full_map(m, torch.rand(3, 512, 512), mode="circular", tile=0)
        print(f"  full 512x512 map: {time.perf_counter() - t0:.2f} s")


if __name__ == "__main__":
    main()
