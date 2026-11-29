"""Holdout per-set metalness error for two runs, ranked by how much the second one loses."""
import sys

import numpy as np

sys.path.insert(0, ".")
import torch

from pbrnet import evaluate as EV
from pbrnet import runs as RUN
from pbrnet import data as DT

a, b = sys.argv[1], sys.argv[2]
splits = DT.make_splits()
pts = EV.points_for("hold", splits)
print("holdout points sets:", len(pts))
print("descriptor caches ready")


def per_set(tag):
    model, cfg = RUN.load_run(tag)
    spec = EV.SPECS["hold"]
    desc = EV._descriptors(pts, "circular", getattr(model, "needs_stats", False),
                           getattr(model, "needs_colour", False), getattr(model, "needs_texture", False))
    desc = EV.with_stats_head(model, desc, pts)
    model.eval()
    outs = []
    with torch.no_grad():
        for s in range(0, len(desc), 8192):
            x = torch.from_numpy(np.asarray(desc[s : s + 8192], dtype=np.float32))
            outs.append(model.predict(x).numpy())
    pred = np.concatenate(outs, 0)
    tgt = np.concatenate([p["tgt"] for p in pts], 0)
    names = np.concatenate([[p["entry"]["set"]] * len(p["ys"]) for p in pts])
    return pred, tgt, None, names


pa, ta, idx, names = per_set(a)
pb, _, _, _ = per_set(b)
rows = []
for n in np.unique(names):
    m = names == n
    ea = ((pa[m, 2] - ta[m, 2]) ** 2).mean()
    eb = ((pb[m, 2] - ta[m, 2]) ** 2).mean()
    gt = ta[m, 2].mean()
    rows.append((eb - ea, n, ea, eb, gt))
rows.sort(reverse=True)
print(f"{'set':34s}{'r18_mse':>10s}{'-r19_mse':>10s}{'delta':>10s}{'gt_metal':>10s}")
for d, n, ea, eb, gt in rows[:12]:
    print(f"{n:34s}{ea:10.5f}{eb:10.5f}{d:+10.5f}{gt:10.3f}")
print("...")
for d, n, ea, eb, gt in rows[-5:]:
    print(f"{n:34s}{ea:10.5f}{eb:10.5f}{d:+10.5f}{gt:10.3f}")
print(f"\nsum: {a} {np.mean([r[2] for r in rows]):.6f}  {b} {np.mean([r[3] for r in rows]):.6f}")
