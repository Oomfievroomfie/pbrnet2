"""Do exact 0/1 targets hurt, given a sigmoid output that cannot emit 0 or 1?"""
import sys

import numpy as np

sys.path.insert(0, ".")
import torch

from pbrnet import data as DT
from pbrnet import evaluate as EV
from pbrnet import runs as RUN

torch.set_num_threads(6)
names = ["roughness", "AO", "metalness"]
splits = DT.make_splits()
pts = EV.points_for("hold", splits)
tgt = np.concatenate([p["tgt"] for p in pts], 0)

model, _ = RUN.load_run("r18_convgate_noblur")
model.eval()
desc = EV._descriptors(pts, "circular", True, True, False)
desc = EV.with_stats_head(model, desc, pts)
outs = []
with torch.no_grad():
    for s in range(0, len(desc), 8192):
        outs.append(model.predict(torch.from_numpy(np.asarray(desc[s : s + 8192], dtype=np.float32))).numpy())
pred = np.clip(np.concatenate(outs, 0), 0.0, 1.0)

print(f"{len(tgt)} sampled pixels")
for c, nm in enumerate(names):
    t, p = tgt[:, c], pred[:, c]
    at0, at1 = t <= 0.0, t >= 1.0
    mid = ~(at0 | at1)
    print(f"\n{nm}: exactly 0 {100 * at0.mean():5.1f}%  exactly 1 {100 * at1.mean():5.1f}%  "
          f"interior {100 * mid.mean():5.1f}%")
    for label, m in (("at 0", at0), ("at 1", at1), ("interior", mid)):
        if m.sum() == 0:
            continue
        e = np.abs(p[m] - t[m])
        print(f"   {label:9s} n={m.sum():7d}  mae {e.mean():.4f}  share of total sq err "
              f"{100 * ((p[m] - t[m]) ** 2).sum() / ((p - t) ** 2).sum():5.1f}%  "
              f"pred mean {p[m].mean():.3f}  pred p99 {np.percentile(p[m], 99):.3f}")
    print(f"   predictions above 0.999: {100 * (p > 0.999).mean():.2f}%   "
          f"below 0.001: {100 * (p < 0.001).mean():.2f}%   "
          f"exactly 0 or 1: {100 * ((p <= 0.0) | (p >= 1.0)).mean():.3f}%")
