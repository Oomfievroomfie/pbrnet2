"""Is the head losing accuracy on metalness? Calibration, saturation and error concentration."""
import json

import numpy as np
import torch

from pbrnet import data as DT
from pbrnet import evaluate as EV
from pbrnet import runs as RUN

torch.set_num_threads(6)
splits = DT.make_splits()
pts = EV.points_for("hold", splits)
tgt = np.concatenate([p["tgt"] for p in pts], 0)
rows = np.concatenate([[p["entry"]["set"]] * len(p["tgt"]) for p in pts])
for tag in ("r7_baseline", "r7_descrnet"):
    model, cfg = RUN.load_run(tag)
    desc = EV._descriptors(pts, "circular", getattr(model, "needs_stats", False))
    outs = []
    with torch.no_grad():
        for s in range(0, len(desc), 8192):
            outs.append(model.predict(torch.from_numpy(np.asarray(desc[s : s + 8192], dtype=np.float32))).numpy())
    pr = np.clip(np.concatenate(outs, 0), 0, 1)
    print("=" * 100)
    print(f"{tag}   {cfg['model']}")
    names = ["roughness", "AO", "metalness"]
    for c in range(3):
        p, g = pr[:, c], tgt[:, c]
        qp = np.quantile(p, [0.01, 0.05, 0.5, 0.95, 0.99])
        qg = np.quantile(g, [0.01, 0.05, 0.5, 0.95, 0.99])
        # calibration slope over equal-width target bins (guard against empty bins)
        edges = np.linspace(0, 1, 21)
        idx = np.clip(np.searchsorted(edges, g, side="right") - 1, 0, 19)
        bm_p, bm_g = [], []
        for b in range(20):
            m = idx == b
            if m.sum() > 100:
                bm_p.append(p[m].mean())
                bm_g.append(g[m].mean())
        slope = np.polyfit(bm_g, bm_p, 1)[0] if len(bm_g) >= 2 else float("nan")
        print(
            f"  {names[c]:10s} pred q01/05/50/95/99 {np.round(qp,3)}  gt {np.round(qg,3)}\n"
            f"             max pred {p.max():.3f} min {p.min():.3f}   calibration slope {slope:.3f}"
            f"   MSE {((p-g)**2).mean():.5f}  MAE {np.abs(p-g).mean():.4f}"
        )
    # metalness separability
    p, g = pr[:, 2], tgt[:, 2]
    lo, hi = g < 0.05, g > 0.95
    print(
        f"  metalness: {lo.mean()*100:.1f}% of px have GT<0.05 (pred mean {p[lo].mean():.3f}, "
        f"90th pct {np.quantile(p[lo],0.9):.3f}); {hi.mean()*100:.1f}% have GT>0.95 "
        f"(pred mean {p[hi].mean():.3f}, 10th pct {np.quantile(p[hi],0.1):.3f})"
    )
    # where does the metalness MSE come from?
    per = {}
    for n in dict.fromkeys(rows.tolist()):
        m = rows == n
        per[n] = (int(m.sum()), float(((p[m] - g[m]) ** 2).sum()), float(np.abs(p[m] - g[m]).sum()))
    tot = sum(v[1] for v in per.values())
    top = sorted(per.items(), key=lambda kv: -kv[1][1])[:12]
    print("  metalness MSE contribution, top sets:")
    for n, (k, se, sa) in top:
        print(f"    {n:26s} {100*se/tot:5.1f}% of total   set MSE {se/k:.4f}  set MAE {sa/k:.4f}")
    # concentration
    shares = sorted((v[1] / tot for v in per.values()), reverse=True)
    print(f"  top 5 sets = {100*sum(shares[:5]):.1f}%, top 20 sets = {100*sum(shares[:20]):.1f}% of metalness MSE")
