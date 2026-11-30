"""Compare the JS compact pyramid against a numpy build of the same crop."""
import json
import subprocess
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "work"))
from pbrnet import data as DT  # noqa: E402

TAG, TEX, SIZE = "r33_stat9hint2", "AA3_cauldron", 96
OUT = ROOT / "web" / "_test"
EXT = 128

sets = {e["set"]: e for e in DT.load_sets()}
alb, *_ = DT.load_arrays(sets[TEX])
H, W = alb.shape[:2]
y0, x0 = (H - SIZE) // 2, (W - SIZE) // 2
crop = np.ascontiguousarray(alb[y0:y0 + SIZE, x0:x0 + SIZE].astype(np.float32) / 255.0)
raw = OUT / f"crop_{TEX}.rgba"
if not raw.exists():
    raise SystemExit("run verify_web.py first to write the crop")

# numpy build
iy = np.arange(-EXT, SIZE + EXT) % SIZE
ix = np.arange(-EXT, SIZE + EXT) % SIZE
ext = crop[iy][:, ix].transpose(2, 0, 1)


def pad_dim(a, dim, n):
    idx = np.arange(n) % a.shape[dim]
    return np.concatenate([a, np.take(a, idx, axis=dim)], axis=dim)


def down2(a):
    for dim in (1, 2):
        if a.shape[dim] % 2:
            a = pad_dim(a, dim, 1)
    a = pad_dim(a, 1, 2)
    a = pad_dim(a, 2, 2)
    h, w = a.shape[1] // 2, a.shape[2] // 2
    return a[:, :2 * h, :2 * w].reshape(3, h, 2, w, 2).mean((2, 4))


def up2(a, tw, th):
    m = a.shape[1] - 1
    r = np.empty((3, 2 * m, a.shape[2]), np.float32)
    r[:, 0::2] = a[:, :m]
    r[:, 1::2] = 0.5 * (a[:, :m] + a[:, 1:])
    m2 = r.shape[2] - 1
    o = np.empty((3, r.shape[1], 2 * m2), np.float32)
    o[:, :, 0::2] = r[:, :, :m2]
    o[:, :, 1::2] = 0.5 * (r[:, :, :m2] + r[:, :, 1:])
    return o[:, :th, :tw]


py = [ext]
cur = ext
for k in range(1, 9):
    dk = down2(cur)
    py.append(dk)
    if k < 8:
        cur = up2(dk, ext.shape[2], ext.shape[1])

dump = OUT / "js_debug2.json"
r = subprocess.run(["node", str(ROOT / "web" / "dump_core.mjs"),
                    str(OUT / f"core_{TAG}.js"), str(OUT / f"weights_{TAG}.json"), str(raw),
                    str(SIZE), str(SIZE), "40", "30", str(dump)], capture_output=True, text=True)
js = json.loads(dump.read_text())
print("js ds0 dims", js["ds0dims"], " py", py[1].shape[1:])
print("js ds0[:8]", np.round(js["ds0"], 6).tolist())
print("py ds0[:8]", np.round(py[1][0].reshape(-1)[:8], 6).tolist())
print("js ds1[:8]", np.round(js["ds1"], 6).tolist())
print("py ds1[:8]", np.round(py[2][0].reshape(-1)[:8], 6).tolist())
