"""Every registered model builds, reports its parameter count, and runs one forward pass.

The input width comes from the trainer's own feature-layout contract:
672 descriptor, +27 chroma, +54 whole-texture octave stats, +27 texture, +9 frozen-head stats.
"""
import sys

import torch

sys.path.insert(0, ".")
from pbrnet.models import REGISTRY, build

BUDGET = 163279
for name in REGISTRY:
    m = build(name)
    n = sum(p.numel() for p in m.parameters())
    pct = 100.0 * (n - BUDGET) / BUDGET
    thumb = torch.rand(4, 3, 32, 32)
    try:
        if getattr(m, "descriptor_model", False):
            w = 672
            w += 27 if getattr(m, "needs_colour", False) else 0
            w += 54 if getattr(m, "needs_stats", False) else 0
            w += 27 if getattr(m, "needs_texture", False) else 0
            w += 9 if hasattr(m, "stats") else 0
            x = torch.rand(4, w)
            y = m(x, thumb) if hasattr(m, "stats") else m(x)
        else:
            y = m(torch.rand(4, 3, 32, 32))
        ok = "ok" if y.shape[-1] == 3 else f"SHAPE {tuple(y.shape)}"
        detail = f"w={w}" if getattr(m, "descriptor_model", False) else "img"
    except Exception as e:  # noqa: BLE001
        ok = f"FAILED {type(e).__name__}: {str(e)[:60]}"
        detail = ""
    flag = "" if abs(pct) <= 25.0 else "  <-- OUTSIDE BRACKET"
    print(f"{name:20s} {n:8d} {pct:+6.1f}%  {ok:12s} {detail}{flag}")
