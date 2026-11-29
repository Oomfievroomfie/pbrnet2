"""Streaming coarse-output path: cost, memory, odd sizes, both boundary modes."""
import sys
import time
import tracemalloc

import numpy as np
import torch

sys.path.insert(0, ".")
from pbrnet import data as DT
from pbrnet import infer as INF
from pbrnet import runs as RUN

torch.set_num_threads(6)
model, _ = RUN.load_run("r18_convgate_noblur")
model.eval()

for tex in ("AHM_handsaw_wood", "AA_ring2"):
    e = [x for x in DT.load_sets() if x["set"] == tex][0]
    alb, *_ = DT.load_arrays(e)
    img = torch.from_numpy(alb.astype(np.float32) / 255.0).permute(2, 0, 1)
    H, W = img.shape[-2:]
    print(f"\n{tex} {W}x{H}")
    t0 = time.perf_counter()
    y_ref = INF.full_map(model, img, "circular")
    t_ref = time.perf_counter() - t0
    print(f"  exact             {t_ref:6.2f} s")
    for s in (2, 4):
        tracemalloc.start()
        t0 = time.perf_counter()
        y = INF.coarse_map(model, img, "circular", stride=s)
        t = time.perf_counter() - t0
        cur, peak = tracemalloc.get_traced_memory()
        tracemalloc.stop()
        d = (y - y_ref).abs().mean((1, 2)).numpy()
        print(f"  coarse s{s}         {t:6.2f} s  ({t_ref / t:.1f}x)  python peak {peak / 1e6:5.0f} MB"
              f"  vs exact {d[0]:.4f}/{d[1]:.4f}/{d[2]:.4f}  shape {tuple(y.shape)}")

# odd / non-power-of-two sizes, both modes, and the wrap contract
print("\nodd sizes and boundary modes")
for (h, w) in ((567, 688), (97, 103), (512, 512)):
    img = torch.rand(3, h, w)
    for mode in ("circular", "replicate"):
        y = INF.coarse_map(model, img, mode, stride=2)
        ok = tuple(y.shape) == (3, h, w) and bool((y >= 0).all() and (y <= 1).all())
        print(f"  {h}x{w} {mode:9s} -> {tuple(y.shape)} range ok {ok}")

# wrap: rolling the input by the period must reproduce the prediction exactly
img = torch.rand(3, 512, 512)
y = INF.coarse_map(model, img, "circular", stride=2)
for roll in (512, 256):
    yr = INF.coarse_map(model, torch.roll(img, roll, dims=2), "circular", stride=2)
    got = float((torch.roll(y, roll, dims=1) - yr).abs().max())
    print(f"  wrap equivariance, roll {roll:4d}: max |diff| {got:.3e}")
yr = INF.coarse_map(model, torch.roll(img, 1, dims=2), "circular", stride=2)
print(f"  wrap equivariance, roll    1: max |diff| "
      f"{float((torch.roll(y, 1, dims=1) - yr).abs().mean()):.4f} (mean, as the exact path also differs)")
