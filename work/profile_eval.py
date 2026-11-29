"""Where does evaluation time go? Time each stage on a small number of sets, then extrapolate."""
import time

import numpy as np
import torch

from pbrnet import data as DT
from pbrnet import descriptor as D
from pbrnet import evaluate as EV
from pbrnet import infer as INF
from pbrnet import runs as RUN

torch.set_num_threads(6)
splits = DT.make_splits()


def t(fn, n=3, label=""):
    fn()
    t0 = time.perf_counter()
    for _ in range(n):
        fn()
    dt = (time.perf_counter() - t0) / n
    print(f"  {label:44s} {dt*1e3:9.1f} ms")
    return dt


print("== stage costs, 4 sets ==")
spec = dict(EV.SPECS["dev"])
spec["nsets"] = 4
pts = EV._points(spec, splits)
print(f"  points: {len(pts)} crops")

e = pts[0]["entry"]
print(f"  first set: {e['set']} {e['width']}x{e['height']}")
t(lambda: DT.load_arrays(e), label="DT.load_arrays (one npz)")
t(lambda: EV._points(dict(EV.SPECS["mon"]), splits), label="_points(mon): 24 sets incl. npz loads")
t(lambda: EV._points(spec, splits), label="_points(4-set dev slice)")

alb, *_ = DT.load_arrays(e)
img = torch.from_numpy(alb.astype(np.float32) / 255.0).permute(2, 0, 1)
img1 = img[None]
H, W = img.shape[-2:]
t(lambda: D.extend_img(img1, "circular"), label="extend_img")
ext = D.extend_img(img1, "circular")
t(lambda: D.build_pyramid(ext, "circular"), n=1, label="build_pyramid on the extended image")
pyr = D.build_pyramid(ext, "circular")
ys = torch.as_tensor(pts[0]["ys"]).long()
xs = torch.as_tensor(pts[0]["xs"]).long()
hint = torch.full((len(ys),), 0.5)
t(
    lambda: D.sample_exact(pyr, ys, xs, H, W, "circular", hint),
    label="sample_exact 2048 px, 223-offset python loop",
)

print()
print("== per-model evaluate() on the same 4 sets, points passed in ==")
for tag in ("r7_descrnet", "r7_descrglobal", "r7_msunet", "r7_pyrconv", "r7_baseline"):
    m, cfg = RUN.load_run(tag)
    t0 = time.perf_counter()
    r = EV.evaluate(m, spec, splits, points=pts)
    dt = time.perf_counter() - t0
    print(f"  {tag:16s} {dt*1e3:9.1f} ms   mae={[round(x, 4) for x in r['mae']]}")
