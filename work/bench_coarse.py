"""Peak working set and wall clock at a chosen resolution, exact vs coarse output."""
import sys
import time

import numpy as np
import torch

sys.path.insert(0, ".")
from pbrnet import infer as INF
from pbrnet import runs as RUN

try:
    import psutil

    proc = psutil.Process()
    peak = lambda: proc.memory_info().peak_wset / 1e9  # noqa: E731
    reset = lambda: proc.memory_info()  # noqa: E731
    HAVE = True
except Exception:  # noqa: BLE001
    HAVE = False
    print("psutil not available; reporting torch tensor sizes only")

torch.set_num_threads(6)
model, _ = RUN.load_run("r18_convgate_noblur")
model.eval()
side = int(sys.argv[1]) if len(sys.argv) > 1 else 2048
img = torch.rand(3, side, side)
print(f"{side}x{side}, threads 6")

for name, fn in (("exact", lambda: INF.full_map(model, img, "circular")),
                 ("coarse s2", lambda: INF.coarse_map(model, img, "circular", 2)),
                 ("coarse s4", lambda: INF.coarse_map(model, img, "circular", 4))):
    t0 = time.perf_counter()
    y = fn()
    t = time.perf_counter() - t0
    extra = ""
    if HAVE:
        extra = f"  peak working set {peak():.2f} GB"
    print(f"  {name:10s} {t:6.2f} s  out {tuple(y.shape)}{extra}")
