"""Locate the first descriptor sample where JS and PyTorch disagree."""
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "work"))
from pbrnet import data as DT  # noqa: E402
from pbrnet import descriptor as D  # noqa: E402

TAG, TEX, SIZE = "r33_stat9hint2", "AA3_cauldron", 96
OUT = ROOT / "web" / "_test"
wj = json.loads((OUT / f"weights_{TAG}.json").read_text(encoding="utf-8"))
M = wj["meta"]

sets = {e["set"]: e for e in DT.load_sets()}
alb, *_ = DT.load_arrays(sets[TEX])
H, W = alb.shape[:2]
y0, x0 = (H - SIZE) // 2, (W - SIZE) // 2
crop = np.ascontiguousarray(alb[y0:y0 + SIZE, x0:x0 + SIZE].astype(np.float32) / 255.0)
img = torch.from_numpy(crop).permute(2, 0, 1)
PX, PY = 40, 30

dump = OUT / "js_debug3.json"
subprocess.run(["node", str(ROOT / "web" / "dump_core.mjs"),
                str(OUT / f"core_{TAG}.js"), str(OUT / f"weights_{TAG}.json"), str(OUT / f"crop_{TEX}.rgba"),
                str(SIZE), str(SIZE), str(PX), str(PY), str(dump)], capture_output=True, text=True)
js = json.loads(dump.read_text())

pyr = D.build_pyramid(D.extend_img(img[None], "circular"), "circular")
ref = D.sample_exact(pyr, torch.tensor([PY]), torch.tensor([PX]), SIZE, SIZE, "circular",
                     torch.tensor([0.5])).numpy()[0]
mine = np.array(js["desc"], np.float64)
d = np.abs(mine - ref)
bad = np.flatnonzero(d > 1e-5)
print(f"descriptor length {len(mine)}, mismatching entries {len(bad)}")
if len(bad):
    i = int(bad[0])
    print(f"first mismatch at {i}: js {mine[i]:.6f} ref {ref[i]:.6f}")
    slot = (i - 3) // 3
    ch = (i - 3) % 3
    lvl = None
    for k, start in enumerate(M["level_start"]):
        if start <= slot < start + M["level_count"][k]:
            lvl, within = k, slot - start
    dy, dx = M["offsets"][slot]
    print(f"  slot {slot} channel {ch}: level {lvl}, within-level {within}, offset (dy,dx)=({dy},{dx})")
    print(f"  level_start {M['level_start']} level_count {M['level_count']}")
    print(f"  zero_slot {M['zero_slot']}")
    yy, xx = (PY + dy) % SIZE, (PX + dx) % SIZE
    print(f"  sample at original ({yy},{xx}) extended ({yy + M['ext']},{xx + M['ext']})")
    # what Python says at that coordinate, and a few neighbours in JS
    print("  ref triple", np.round(ref[i - ch:i - ch + 3], 6))
    print("  js  triple", np.round(mine[i - ch:i - ch + 3], 6))
    print("  descriptor offsets count", len(M["offsets"]), " DIM", M["dim"])
else:
    print("descriptor matches")
print("chroma mismatch count", int(np.sum(np.abs(np.array(js["chroma"]) - 0) > 1e5)))
