"""One fresh process per measurement: where the 2K inference memory actually goes."""
import sys
import time

import numpy as np
import torch

sys.path.insert(0, ".")
from pbrnet import descriptor as D
from pbrnet import infer as INF
from pbrnet import runs as RUN

import psutil

proc = psutil.Process()
torch.set_num_threads(6)
stage = sys.argv[1] if len(sys.argv) > 1 else "full"
S = int(sys.argv[2]) if len(sys.argv) > 2 else 2048

if stage != "import":
    model, _ = RUN.load_run("r18_convgate_noblur")
    model.eval()
img = torch.rand(3, S, S)
rss0 = proc.memory_info().rss / 1e9
if stage == "import":
    pass
elif stage == "pyramid":
    pyr = D.build_pyramid(D.extend_img(img[None], "circular"), "circular")
    time.sleep(0.1)
elif stage == "full":
    t0 = time.perf_counter()
    with torch.no_grad():
        y = INF.full_map(model, img, "circular")
    print(f"  full_map {time.perf_counter() - t0:.2f} s")
print(f"stage={stage} {S}px  rss before {rss0:.2f} GB  rss after "
      f"{proc.memory_info().rss / 1e9:.2f} GB  peak {proc.memory_info().peak_wset / 1e9:.2f} GB")
if stage == "pyramid":
    tot = sum(lv.numel() * lv.element_size() for lv in pyr)
    print(f"  pyramid holds {tot / 1e6:.0f} MB in {len(pyr)} levels, each "
          f"{pyr[0].shape[-2]}x{pyr[0].shape[-1]}x3")
