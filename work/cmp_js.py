"""Compare JS intermediates against PyTorch for one pixel of the test crop."""
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "work"))
from build_stats import stats_from_image  # noqa: E402
from pbrnet import data as DT  # noqa: E402
from pbrnet import descriptor as D  # noqa: E402
from pbrnet import runs as RUN  # noqa: E402

TAG, TEX, SIZE = "r33_stat9hint2", "AA3_cauldron", 96
OUT = ROOT / "web" / "_test"
core = OUT / f"core_{TAG}.js"
weights = OUT / f"weights_{TAG}.json"
raw = OUT / f"crop_{TEX}.rgba"

sets = {e["set"]: e for e in DT.load_sets()}
alb, *_ = DT.load_arrays(sets[TEX])
H, W = alb.shape[:2]
y0, x0 = (H - SIZE) // 2, (W - SIZE) // 2
crop = alb[y0:y0 + SIZE, x0:x0 + SIZE]
img = torch.from_numpy(crop.astype(np.float32) / 255.0).permute(2, 0, 1)

PX, PY = 40, 30
dump = OUT / "js_debug.json"
r = subprocess.run(["node", str(ROOT / "web" / "dump_core.mjs"), str(core), str(weights), str(raw),
                    str(SIZE), str(SIZE), str(PX), str(PY), str(dump)],
                   capture_output=True, text=True)
print(r.stdout)
if r.stderr.strip():
    print("stderr:", r.stderr[:1500])
js = json.loads(dump.read_text())

model, _ = RUN.load_run(TAG)
model.eval()
ref_g = stats_from_image(img[None], "circular").numpy()
pyr = D.build_pyramid(D.extend_img(img[None], "circular"), "circular")
desc = D.sample_exact(pyr, torch.tensor([PY]), torch.tensor([PX]), SIZE, SIZE, "circular",
                      torch.tensor([0.5]))
with torch.no_grad():
    ref_s9 = model.head9(torch.from_numpy(ref_g[None])).numpy()[0]
    ref_chroma = D.colour_feats(desc).numpy()[0]
    ref_local = model._local(desc).numpy()[0]
    feat = torch.cat([desc, torch.from_numpy(ref_chroma[None]), torch.from_numpy(ref_local[None]),
                      torch.from_numpy(ref_s9[None])], 1)
    ref_logits = model.out(model.trunk(feat)).numpy()[0]

def cmp(name, a, b):
    a, b = np.asarray(a, np.float64), np.asarray(b, np.float64)
    print(f"  {name:8s} max|diff| {np.abs(a - b).max():.6f}   js[0:3] {np.round(a[:3], 4)}  "
          f"py[0:3] {np.round(b[:3], 4)}")

print("stage comparison (js vs pytorch)")
cmp("gstats", js["g"], ref_g)
cmp("s9", js["s9"], ref_s9)
cmp("desc", js["desc"], desc.numpy()[0])
cmp("chroma", js["chroma"], ref_chroma)
cmp("local", js["local"], ref_local)
cmp("logits", js["logits"], ref_logits)
