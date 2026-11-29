"""End-to-end equality of the compact pyramid, then time and peak memory in a fresh process."""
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
stage = sys.argv[1] if len(sys.argv) > 1 else "check"
S = int(sys.argv[2]) if len(sys.argv) > 2 else 2048

if stage == "check":
    for tex in ("AA3_cauldron", "AHM_handsaw_wood", "AA_ring2"):
        e = [x for x in DT.load_sets() if x["set"] == tex][0]
        alb, *_ = DT.load_arrays(e)
        img = torch.from_numpy(alb.astype(np.float32) / 255.0).permute(2, 0, 1)
        for mode in ("circular", "replicate"):
            real = D.build_pyramid
            with torch.no_grad():
                a = INF.full_map(model, img, mode)          # compact, as shipped
                D.build_pyramid = lambda im, m, compact=True: real(im, m, compact=False)
                b = INF.full_map(model, img, mode)          # full-size levels
                D.build_pyramid = real
            print(f"  {tex:18s} {mode:9s} equal {torch.equal(a, b)} "
                  f"max |diff| {float((a - b).abs().max()):.3e}")
else:
    e = [x for x in DT.load_sets() if x["set"] == "AHM_handsaw_wood"][0]
    alb, *_ = DT.load_arrays(e)
    base = alb.astype(np.float32) / 255.0
    reps = -(-S // base.shape[0])
    big = np.tile(base, (reps, reps, 1))[:S, :S]
    assert big.shape[:2] == (S, S)
    img = torch.from_numpy(np.ascontiguousarray(big)).permute(2, 0, 1)
    rss0 = proc.memory_info().rss / 1e9
    if stage == "pyramid":
        pyr = D.build_pyramid(D.extend_img(img[None], "circular"), "circular", compact=True)
        held = sum(lv.numel() * lv.element_size() for lv in pyr) / 1e6
        print(f"  levels now hold {held:.0f} MB")
    else:
        t0 = time.perf_counter()
        with torch.no_grad():
            y = INF.full_map(model, img, "circular")
        print(f"  full_map {time.perf_counter() - t0:.2f} s")
    print(f"stage={stage} {S}px  rss before {rss0:.2f} GB  after {proc.memory_info().rss / 1e9:.2f} GB "
          f"peak {proc.memory_info().peak_wset / 1e9:.2f} GB")
