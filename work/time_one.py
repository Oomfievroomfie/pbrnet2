"""Wall-clock inference for one texture with the recommended model, measured not estimated."""
import sys
import time

import numpy as np
import torch

sys.path.insert(0, ".")
from pbrnet import data as DT
from pbrnet import infer as INF
from pbrnet import runs as RUN

tex = sys.argv[1] if len(sys.argv) > 1 else "AHM_handsaw_wood"
tag = sys.argv[2] if len(sys.argv) > 2 else "r18_convgate_noblur"
reps = int(sys.argv[3]) if len(sys.argv) > 3 else 3
torch.set_num_threads(6)

e = [x for x in DT.load_sets() if x["set"] == tex][0]
alb, rough, ao, metal = DT.load_arrays(e)
img = torch.from_numpy(alb.astype(np.float32) / 255.0).permute(2, 0, 1)
H, W = img.shape[-2:]
model, cfg = RUN.load_run(tag)
print(f"{tex} {W}x{H} ({H * W / 1e6:.2f} Mpx)  model {cfg['model']} params "
      f"{sum(p.numel() for p in model.parameters())}")

times = []
for i in range(reps):
    t0 = time.perf_counter()
    with torch.no_grad():
        INF.set_global(model, img)
        y = INF.full_map(model, img, "circular")
    dt = time.perf_counter() - t0
    times.append(dt)
    print(f"  run {i + 1}: {dt:6.2f} s   out {tuple(y.shape)} mean {y.mean():.4f}")

best = min(times)
print(f"best {best:.2f} s, median {np.median(times):.2f} s, "
      f"throughput {H * W / best / 1e6:.2f} Mpx/s, per-Mpx {best / (H * W / 1e6):.2f} s")

# what the same image costs at the tile sizes the benchmarks use
for px in (1024, 2048):
    print(f"  scaled to {px}x{px}: {best * (px * px) / (H * W):.1f} s")
