"""Did the optimizer actually use the per-channel gain, and what happened at the 0/1 targets?"""
import sys

import numpy as np
import torch

sys.path.insert(0, ".")
from pbrnet import data as DT
from pbrnet import evaluate as EV
from pbrnet import runs as RUN

torch.set_num_threads(6)
names = ["roughness", "AO", "metalness"]
splits = DT.make_splits()
pts = EV.points_for("hold", splits)
tgt = np.concatenate([p["tgt"] for p in pts], 0)
desc_cache = {}

for tag in sys.argv[1:]:
    model, cfg = RUN.load_run(tag)
    g = getattr(model, "logit_gain", None)
    b = getattr(model, "logit_bias", None)
    print(f"\n{tag}  params {sum(p.numel() for p in model.parameters())}")
    if g is not None:
        print(f"  learned logit gain {np.round(g.detach().numpy(), 3).tolist()}  "
              f"bias {np.round(b.detach().numpy(), 3).tolist()}")
    model.eval()
    key = (cfg["model"],)
    desc = EV._descriptors(pts, "circular", getattr(model, "needs_stats", False),
                           getattr(model, "needs_colour", False),
                           getattr(model, "needs_texture", False))
    desc = EV.with_stats_head(model, desc, pts)
    outs = []
    with torch.no_grad():
        for s in range(0, len(desc), 8192):
            outs.append(model.predict(torch.from_numpy(np.asarray(desc[s : s + 8192], dtype=np.float32))).numpy())
    pred = np.clip(np.concatenate(outs, 0), 0.0, 1.0)
    err = pred - tgt
    mse = (err**2).mean(0)
    print(f"  hold mse {np.round(mse, 5).tolist()}  mean {mse.mean():.5f}  "
          f"metal_mae {np.abs(err[:, 2]).mean():.4f}")
    for c, nm in enumerate(names):
        for label, mask in (("=0", tgt[:, c] <= 0.0), ("=1", tgt[:, c] >= 1.0)):
            if mask.sum() < 50:
                continue
            e = np.abs(pred[mask, c] - tgt[mask, c])
            exact = 100 * ((pred[mask, c] <= 0.0) | (pred[mask, c] >= 1.0)).mean()
            print(f"   {nm:9s} target {label} n={mask.sum():7d} mae {e.mean():.4f} "
                  f"pred mean {pred[mask, c].mean():.4f}  exactly hit {exact:5.1f}%  "
                  f"share of sq err {100 * ((pred[mask, c] - tgt[mask, c]) ** 2).sum() / ((pred[:, c] - tgt[:, c]) ** 2).sum():5.1f}%")
