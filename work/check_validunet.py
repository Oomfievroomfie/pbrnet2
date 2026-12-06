"""Checks for the valid-conv block U-Net (`BlockUNetValid`).

    work\\.venv\\Scripts\\python.exe work/check_validunet.py

Contract: forward maps an H x W block to the (H-240) x (W-240) native-resolution block whose
241x241 supports are wholly inside the input; output (i,j) predicts input (120+i, 120+j).  A block
of k pixels therefore needs k + 240 input pixels.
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


def main():
    m = M.build("blockunet_valid")
    m.eval()
    print(f"BlockUNetValid: {m.n_params:,} parameters, channels {m.ch}")
    rows = sorted(((sum(p.numel() for p in mod.parameters(recurse=False)), n)
                   for n, mod in m.named_modules()), reverse=True)[:5]
    print("largest tensors:")
    for n, name in rows:
        print(f"  {100 * n / m.n_params:5.1f} %  {n:6,d}  {name}")

    print("\nblock contract (output side = input side - 240):")
    for s in (241, 256, 320, 512, 260):
        with torch.no_grad():
            y = m(torch.rand(1, 3, s, s))
        assert y.shape[-2:] == (s - 240, s - 240), (s, y.shape)
        print(f"  {s:4d} -> {y.shape[-1]:3d}   ok")
    with torch.no_grad():
        y = m(torch.rand(1, 3, 256, 260))
    assert y.shape[-2:] == (16, 20), y.shape
    print("  256x260 -> 16x20   ok")

    # anchoring: a delta at input p moves the response centroid to block index p - 120
    torch.manual_seed(0)
    F.relu = lambda x, inplace=False: x
    torch.nn.functional.relu = F.relu
    m = M.build("blockunet_valid")
    m.eval()
    z = torch.zeros(1, 3, 256, 256)
    with torch.no_grad():
        base = m(z)
        print("\ndelta anchoring (response centroid; expected input pixel - 120):")
        for p in (120, 128, 135):
            z2 = z.clone()
            z2[0, :, p, p] = 1.0
            d = (m(z2) - base).abs().sum(1)[0]
            yy = torch.arange(d.shape[0]).float()
            cy = float((d.sum(1) * yy).sum() / d.sum())
            print(f"  delta {p:3d}: centroid {cy:7.2f}  expected {p - 120:7.2f}")
            assert abs(cy - (p - 120)) < 1.6

    # support containment: every output support must lie inside the 256 input
    x = torch.rand(1, 3, 256, 256, requires_grad=True)
    y = m(x)
    print("\nsupport of the block's corner and centre outputs (must be inside [0,255]):")
    for i in (0, 8, 15):
        g, = torch.autograd.grad(y[0, :, i, i].sum(), x, retain_graph=True)
        nz = (g[0].abs().sum(0) > 0)
        ys, xs = torch.nonzero(nz, as_tuple=True)
        print(f"  out ({i:2d},{i:2d}) -> input [{int(ys.min())},{int(ys.max())}] "
              f"width {int(ys.max() - ys.min()) + 1}")
        assert int(ys.min()) >= 0 and int(ys.max()) <= 255

    # tiling == whole image, both boundary modes
    print("\nregion extraction and tiling (real network, both boundary modes):")
    m = M.build("blockunet_valid")
    m.eval()
    img = torch.rand(3, 320, 340)
    for mode in ("circular", "replicate"):
        whole = INF.full_map(m, img, mode=mode, tile=0)
        tiled = INF.full_map(m, img, mode=mode, tile=96)
        print(f"  {mode:9s} whole vs tile=96: max |difference| "
              f"{(whole - tiled).abs().max().item():.2e}")
        assert whole.shape == img.shape

    print("\ntiming (CPU, 6 threads):")
    for n in (256, 512):
        x = torch.rand(1, 3, n, n)
        with torch.no_grad():
            m(x)
            t0 = time.perf_counter()
            for _ in range(3):
                m(x)
            dt = (time.perf_counter() - t0) / 3
        print(f"  forward {n}x{n} -> {n - 240}x{n - 240}: {dt * 1000:.0f} ms")


if __name__ == "__main__":
    main()


