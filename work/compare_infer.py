"""Like-for-like inference cost: every model measured in the same harness, in both settings.

Exact = every pixel (the setting the report's section 4 numbers use).  Lattice = stride-2 nodes with
the three maps blended up (section 8.11).  One process, idle machine, sequential.
"""
import sys
import time

import numpy as np
import torch

sys.path.insert(0, ".")
from pbrnet import data as DT
from pbrnet import infer as INF
from pbrnet import runs as RUN

try:
    import psutil

    proc = psutil.Process()
    HAVE = True
except Exception:  # noqa: BLE001
    HAVE = False

torch.set_num_threads(6)
runs = [("baseline", "r4_baseline"), ("descrnet", "r4_descrnet"), ("descrconvgate", "r18_convgate_noblur")]
models = [(name, RUN.load_run(tag)[0]) for name, tag in runs]
for _, m in models:
    m.eval()

e = [x for x in DT.load_sets() if x["set"] == "AHM_handsaw_wood"][0]
alb, *_ = DT.load_arrays(e)
base = alb.astype(np.float32) / 255.0

for S in (1024, 2048):
    reps = -(-S // base.shape[0])  # ceil, so the tiling actually reaches S x S
    big = np.tile(base, (reps, reps, 1))[:S, :S]
    assert big.shape[:2] == (S, S), big.shape
    img = torch.from_numpy(np.ascontiguousarray(big)).permute(2, 0, 1)
    print(f"\n{S}x{S} synthetic (tiled real texture), threads 6, one process, sequential")
    print(f"{'model':16s}{'setting':10s}{'wall':>9s}{'peak WS':>10s}")
    for name, m in models:
        for setting, fn in (("exact", lambda m=m: INF.full_map(m, img, "circular")),
                            ("stride 2", lambda m=m: INF.coarse_map(m, img, "circular", 2))):
            t0 = time.perf_counter()
            with torch.no_grad():
                y = fn()
            dt = time.perf_counter() - t0
            ws = f"{proc.memory_info().peak_wset / 1e9:.2f} GB" if HAVE else "-"
            print(f"{name:16s}{setting:10s}{dt:8.2f}s{ws:>10s}")
            del y
