"""End-to-end check: the whole map must be bit-identical, then cost and peak memory."""
import sys
import time

import numpy as np
import torch

sys.path.insert(0, ".")
from pbrnet import data as DT
from pbrnet import descriptor as D
from pbrnet import infer as INF
from pbrnet import runs as RUN

import psutil

proc = psutil.Process()
torch.set_num_threads(6)
model, _ = RUN.load_run("r18_convgate_noblur")
model.eval()

print("full map, fast assembly vs row-wise assembly")
for tex in ("AA3_cauldron", "AHM_handsaw_wood", "AA_ring2"):
    e = [x for x in DT.load_sets() if x["set"] == tex][0]
    alb, *_ = DT.load_arrays(e)
    img = torch.from_numpy(alb.astype(np.float32) / 255.0).permute(2, 0, 1)
    for mode in ("circular", "replicate"):
        fast_impl = D.sample_exact
        D.sample_exact = D.sample_exact_rowwise
        with torch.no_grad():
            a = INF.full_map(model, img, mode)
        D.sample_exact = fast_impl
        with torch.no_grad():
            b = INF.full_map(model, img, mode)
        print(f"  {tex:18s} {mode:9s} equal {torch.equal(a, b)}  "
              f"max |diff| {float((a - b).abs().max()):.3e}")

print("\ncost and peak working set, one process, sequential")
e = [x for x in DT.load_sets() if x["set"] == "AHM_handsaw_wood"][0]
alb, *_ = DT.load_arrays(e)
base = alb.astype(np.float32) / 255.0
for S in (1024, 2048):
    reps = -(-S // base.shape[0])
    big = np.tile(base, (reps, reps, 1))[:S, :S]
    assert big.shape[:2] == (S, S)
    img = torch.from_numpy(np.ascontiguousarray(big)).permute(2, 0, 1)
    before = proc.memory_info().rss / 1e9
    t0 = time.perf_counter()
    with torch.no_grad():
        y = INF.full_map(model, img, "circular")
    dt = time.perf_counter() - t0
    print(f"  {S}x{S}  {dt:6.2f} s   peak working set {proc.memory_info().peak_wset / 1e9:.2f} GB "
          f"(rss before {before:.2f} GB)")
    del y
