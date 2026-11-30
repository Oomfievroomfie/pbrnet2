"""Compare the page's intermediates against PyTorch for one pixel of the test crop.

Usage: python work/cmp_stage.py <tag> <texture> <size> <px> <py>

Replaces the old hardcoded work/cmp_js.py, which only knew one tag and one pixel.
"""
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

TAG = sys.argv[1] if len(sys.argv) > 1 else "r43_ship"
TEX = sys.argv[2] if len(sys.argv) > 2 else "AA3_cauldron"
SIZE = int(sys.argv[3]) if len(sys.argv) > 3 else 96
PX = int(sys.argv[4]) if len(sys.argv) > 4 else 84
PY = int(sys.argv[5]) if len(sys.argv) > 5 else 95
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

dump = OUT / f"js_debug_{PX}_{PY}.json"
r = subprocess.run(["node", str(ROOT / "web" / "dump_core.mjs"), str(core), str(weights), str(raw),
                    str(SIZE), str(SIZE), str(PX), str(PY), str(dump)],
                   capture_output=True, text=True)
if r.returncode != 0:
    print(r.stdout, r.stderr[:2000])
    sys.exit(1)
js = json.loads(dump.read_text())

model, _ = RUN.load_run(TAG)
model.eval()
with torch.no_grad():
    g = stats_from_image(img[None]).numpy().reshape(1, 54)
    pyr = D.build_pyramid(D.extend_img(img[None], "circular"), "circular")
    desc = D.sample_exact(pyr, torch.tensor([PY]), torch.tensor([PX]), SIZE, SIZE, "circular",
                          torch.tensor([0.5]))[0].numpy()
    d1 = torch.from_numpy(desc)[None]
    x = torch.cat([d1, D.colour_feats(d1), torch.from_numpy(g)], 1)
    assert x.shape[1] == 753, x.shape
    s9 = model.head9(x[:, 699:753])
    gate = float(model.gate(x)[0, 0])
    z = [x[:, :672].clone(), x[:, 672:699], model._local(x[:, :672].clone()), s9]
    loc = z[2].detach()[0].numpy()
    if getattr(model, "stats_trunk", False):
        z.append(x[:, 699:753])
    base = model.head(model.out(model.trunk(torch.cat(z, 1))))[0]

print(f"{TAG} pixel ({PX},{PY})")
print(f"  g      max|diff| {np.abs(np.array(js['g']) - g[0]).max():.3e}")
print(f"  desc   max|diff| {np.abs(np.array(js['desc']) - desc[:D.DIM]).max():.3e}")
print(f"  chroma max|diff| {np.abs(np.array(js['chroma']) - x[0, 672:699].numpy()).max():.3e}")
print(f"  local  max|diff| {np.abs(np.array(js['local']) - loc).max():.3e}")
print(f"  s9     max|diff| {np.abs(np.array(js['s9']) - s9[0].numpy()).max():.3e}")
print(f"  logits js {np.round(js['logits'], 5)}  torch {np.round(base.numpy(), 5)}")
print(f"  gate   js {js['gate']:.6f}  torch {gate:.6f}")
