"""Generate the page, then check the JS pipeline against PyTorch on a real texture."""
import json
import subprocess
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "work"))
from pbrnet import data as DT  # noqa: E402
from pbrnet import infer as INF  # noqa: E402
from pbrnet import runs as RUN  # noqa: E402

TAG = sys.argv[1] if len(sys.argv) > 1 else "r33_stat9hint2"
TEX = sys.argv[2] if len(sys.argv) > 2 else "AA3_cauldron"
OUT = ROOT / "web" / "_test"
OUT.mkdir(parents=True, exist_ok=True)

# 1. generate the page and the standalone weights/core for the harness
tag = f"runs/{TAG}"
subprocess.run([sys.executable, str(ROOT / "work" / "gen_web.py"),
                "--run", tag,
                "--out", f"web/pbr_infer_{TAG}.html",
                "--emit-core", f"web/_test/core_{TAG}.js"], check=True)

# 2. dump the same weights the page embeds, as a JSON file the harness can read
html = (ROOT / "web" / f"pbr_infer_{TAG}.html").read_text(encoding="utf-8")
start = html.index("const WEIGHTS = ") + len("const WEIGHTS = ")
end = html.index(";\n", start)
weights = assertable = html[start:end]
(OUT / f"weights_{TAG}.json").write_text(weights, encoding="utf-8")
import base64

wb = html.index('const WASM_B64 = "') + len('const WASM_B64 = "')
we = html.index('";', wb)
(OUT / f"weights_{TAG}.wasm").write_bytes(base64.b64decode(html[wb:we]))
print(f"weights json {len(weights) / 1024:.0f} KB, wasm {(OUT / f'weights_{TAG}.wasm').stat().st_size} bytes")

# 3. the input image as raw RGBA, and PyTorch's answer for several hints and both modes
sets = {e["set"]: e for e in DT.load_sets()}
e = sets[TEX]
alb, *_ = DT.load_arrays(e)
H, W = alb.shape[:2]
rgba = np.concatenate([alb, np.full((H, W, 1), 255, np.uint8)], 2)
(OUT / f"in_{TEX}.rgba").write_bytes(rgba.tobytes())

model, cfg = RUN.load_run(TAG)
model.eval()
expected = {}
cases = [(m, h) for m in ("circular", "replicate") for h in (0.5, 0.0, 1.0)]
for mode, hint in cases:
    with __import__("torch").no_grad():
        y = INF.full_map(model, img=__import__("torch").from_numpy(
            alb.astype(np.float32) / 255.0).permute(2, 0, 1), mode=mode, hint=hint)
    key = f"{mode}_{hint}"
    expected[key] = {"mode": mode, "hint": hint,
                     "roughness": y[0].reshape(-1).numpy().round(6).tolist(),
                     "ao": y[1].reshape(-1).numpy().round(6).tolist(),
                     "metalness": y[2].reshape(-1).numpy().round(6).tolist()}
    print(f"  pytorch {key}: mean {[round(float(y[i].mean()), 4) for i in range(3)]}")
(OUT / f"expected_{TEX}.json").write_text(json.dumps(expected), encoding="utf-8")

# 4. run the JS harness
r = subprocess.run(["node", str(ROOT / "web" / "test_web.mjs"),
                    str(OUT / f"core_{TAG}.js"), str(OUT / f"weights_{TAG}.json"),
                    str(OUT / f"in_{TEX}.rgba"), str(W), str(H),
                    str(OUT / f"expected_{TEX}.json")],
                   capture_output=True, text=True)
print(r.stdout)
if r.stderr.strip():
    print("stderr:", r.stderr[:2000])
sys.exit(r.returncode)
