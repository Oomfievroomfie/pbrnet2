"""How much error signal can reach the logits at the model's own output values?

For each head, d(output)/d(logit) at the prediction p is what multiplies every per-pixel gradient.
If it is ~0 the pixel is dead: its error cannot move the network, and the checkpoint's MSE says nothing
about whether that deadness is correct confidence or a saturated, untrainable state.
"""
import sys

import numpy as np

sys.path.insert(0, ".")
import torch

from pbrnet import data as DT
from pbrnet import evaluate as EV
from pbrnet import runs as RUN

torch.set_num_threads(6)
points = EV.points_for("hold", DT.make_splits())
tgt = np.concatenate([p["tgt"] for p in points], 0)


def deriv(head, p):
    p = np.clip(p, 0.0, 1.0)
    if head == "sigmoid":
        return p * (1.0 - p)
    if head == "scaled":
        s = (p + 0.1) / 1.2
        s = np.clip(s, 1e-12, 1 - 1e-12)
        return 1.2 * s * (1 - s)
    if head in ("linear", "linear_clamped"):
        return ((p > 0.0) & (p < 1.0)).astype(np.float64)
    raise ValueError(head)


HEADS = {
    "r18_convgate_noblur": "sigmoid",
    "r24_convgate_gain": "sigmoid",
    "r25_convgate_lin": "linear",
    "r26_convgate_linclamp": "linear_clamped",
    "r27_convgate_scaled": "scaled",
    "r28_scaled_ft": "scaled",
    "r28_sigmoid_ft": "sigmoid",
    "r29_scaled_w2": "scaled",
    "r29_scaled_tex": "scaled",
    "r29_scaled_statgate": "scaled",
}
for tag, head in HEADS.items():
    model, cfg = RUN.load_run(tag)
    model.eval()
    desc = EV._descriptors(points, "circular", getattr(model, "needs_stats", False),
                           getattr(model, "needs_colour", False), getattr(model, "needs_texture", False))
    desc = EV.with_stats_head(model, desc, points)
    outs = []
    with torch.no_grad():
        for s in range(0, len(desc), 8192):
            outs.append(model.predict(torch.from_numpy(np.asarray(desc[s : s + 8192], dtype=np.float32))).numpy())
    pred = np.clip(np.concatenate(outs, 0), 0.0, 1.0)
    p = pred[:, 2]
    t = tgt[:, 2]
    g = deriv(head, p)
    hist, _ = np.histogram(p, bins=10, range=(0.0, 1.0))
    hist = (100.0 * hist / len(p)).round(1)
    zero_gt = t <= 0.0
    print(f"\n{tag}   head={head}")
    print(f"  metalness histogram, 10 bins over [0,1] (%) : {hist.tolist()}")
    print(f"  d(out)/d(logit): median {np.median(g):.4f}  p10 {np.percentile(g, 10):.4f}  "
          f"p90 {np.percentile(g, 90):.4f}")
    print(f"  dead pixels (derivative < 1e-3): {100 * (g < 1e-3).mean():5.1f}% of all, "
          f"{100 * (g[zero_gt] < 1e-3).mean():5.1f}% of the 86%-majority zero-metal targets")
    print(f"  usable gradient at the value it actually emits on zero-metal targets: "
          f"{np.median(g[zero_gt]):.4f}")
