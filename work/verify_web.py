"""End-to-end check of the generated page's JS against PyTorch, on a small crop of a real texture.

A crop keeps it fast; both boundary modes and three hints are still compared, because the boundary rule
and the hint override are the parts most likely to be wrong.
"""
import argparse
import base64
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "work"))
from pbrnet import data as DT  # noqa: E402
from pbrnet import infer as INF  # noqa: E402
from pbrnet import runs as RUN  # noqa: E402

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("tag", nargs="?", default="r33_stat9hint2")
parser.add_argument("texture", nargs="?", default="AA3_cauldron")
parser.add_argument("size", nargs="?", type=int, default=96)
parser.add_argument("--which", choices=("best", "last"), default="best")
args = parser.parse_args()
TAG, TEX, SIZE = args.tag, args.texture, args.size
OUT = ROOT / "data" / "web_check" / f"{TAG}_{args.which}"
OUT.mkdir(parents=True, exist_ok=True)
page = OUT / f"pbr_infer_{TAG}.html"

subprocess.run([sys.executable, str(ROOT / "work" / "gen_web.py"), "--run", f"runs/{TAG}",
                "--which", args.which,
                "--out", str(page),
                "--emit-core", str(OUT / f"core_{TAG}.js")], check=True)
html = page.read_text(encoding="utf-8")
start = html.index("const WEIGHTS = ") + len("const WEIGHTS = ")
weights = html[start:html.index(";\n", start)]
(OUT / f"weights_{TAG}.json").write_text(weights, encoding="utf-8")
wb = html.index('const WASM_B64 = "') + len('const WASM_B64 = "')
(OUT / f"weights_{TAG}.wasm").write_bytes(base64.b64decode(html[wb:html.index('";', wb)]))

sets = {e["set"]: e for e in DT.load_sets()}
alb, *_ = DT.load_arrays(sets[TEX])
H, W = alb.shape[:2]
y0, x0 = (H - SIZE) // 2, (W - SIZE) // 2
crop = alb[y0:y0 + SIZE, x0:x0 + SIZE]
rgba = np.concatenate([crop, np.full((SIZE, SIZE, 1), 255, np.uint8)], 2)
(OUT / f"crop_{TEX}.rgba").write_bytes(rgba.tobytes())

model, _ = RUN.load_run(TAG, args.which)
model.eval()
img = torch.from_numpy(crop.astype(np.float32) / 255.0).permute(2, 0, 1)
expected = {}
for mode in ("circular", "replicate"):
    for hint in (0.5, 0.0, 1.0):
        with torch.no_grad():
            y = INF.full_map(model, img, mode=mode, hint=hint)
        key = f"{mode}_{hint}"
        expected[key] = {"mode": mode, "hint": hint,
                         "roughness": np.round(y[0].reshape(-1).numpy(), 6).tolist(),
                         "ao": np.round(y[1].reshape(-1).numpy(), 6).tolist(),
                         "metalness": np.round(y[2].reshape(-1).numpy(), 6).tolist()}
        print(f"  pytorch {key}: r/ao/m mean {[round(float(y[i].mean()), 4) for i in range(3)]}")
(OUT / f"expected_{TEX}.json").write_text(json.dumps(expected), encoding="utf-8")

r = subprocess.run(["node", str(ROOT / "web" / "check_core.mjs"),
                    str(OUT / f"core_{TAG}.js"), str(OUT / f"weights_{TAG}.json"),
                    str(OUT / f"crop_{TEX}.rgba"), str(SIZE), str(SIZE),
                    str(OUT / f"expected_{TEX}.json")], capture_output=True, text=True)
print(r.stdout)
if r.stderr.strip():
    print("stderr:", r.stderr[:3000])
sys.exit(r.returncode)
