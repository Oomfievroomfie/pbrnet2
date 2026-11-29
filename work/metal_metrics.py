"""Metalness metrics in the language of the failure mode: missed and spurious metal regions.

Channel MSE/MAE average over all pixels, and 88.7 % of pixels are non-metal, so a model can look
fine while still putting a spurious metal patch somewhere on every second texture, or while
under-calling every real metal surface.  These are the two failure modes a human has to fix by
hand, so measure them separately.

  miss rate       fraction of truly-metal pixels (GT > 0.95) predicted below 0.5
  false-alarm rate fraction of truly-non-metal pixels (GT < 0.05) predicted above 0.5
  set-level       per texture: mean GT metalness vs mean predicted metalness, and whether the
                  model at least ranks metal-bearing textures above non-metal ones
"""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from pbrnet import data as DT
from pbrnet import evaluate as EV
from pbrnet import runs as RUN

ROOT = Path(__file__).resolve().parent.parent


@torch.no_grad()
def predict(model, pts):
    if getattr(model, "descriptor_model", False):
        desc = EV._descriptors(pts, "circular", getattr(model, "needs_stats", False))
        outs = []
        for s in range(0, len(desc), 8192):
            outs.append(model.predict(torch.from_numpy(np.asarray(desc[s : s + 8192], dtype=np.float32))).numpy())
        return np.concatenate(outs, 0)
    buf, cur = [], None
    for p in pts:
        if cur is None or p["entry"]["set"] != cur["set"]:
            cur = p["entry"]
            alb, *_ = DT.load_arrays(cur)
            img = torch.from_numpy(alb.astype(np.float32) / 255.0).permute(2, 0, 1)
            INF.set_global(model, img)
        y = INF.predict_region(model, img, p["y0"], p["x0"], p["size"], "circular")
        buf.append(y[:, p["iy"], p["ix"]].numpy().T)
    return np.concatenate(buf, 0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tags", nargs="+", required=True)
    ap.add_argument("--spec", default="hold")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    from pbrnet import infer as INF  # noqa: F401  (used in predict for conv models)

    splits = DT.make_splits()
    pts = EV.points_for(a.spec, splits)
    tgt = np.concatenate([p["tgt"] for p in pts], 0)
    rows = np.concatenate([[p["entry"]["set"]] * len(p["tgt"]) for p in pts])
    names = list(dict.fromkeys(rows.tolist()))
    g = tgt[:, 2]
    lo, hi = g < 0.05, g > 0.95
    res = {}
    print(f"{'tag':22s}{'metalMAE':>9s}{'metalMSE':>10s}{'miss':>7s}{'falsealarm':>11s}{'pred|GT>0.95':>13s}{'p10|GT>0.95':>12s}{'balMSE':>9s}")
    for tag in a.tags:
        model, cfg = RUN.load_run(tag)
        pr = np.clip(predict(model, pts), 0, 1)
        p = pr[:, 2]
        miss = float((p[hi] < 0.5).mean()) if hi.any() else float("nan")
        fa = float((p[lo] > 0.5).mean()) if lo.any() else float("nan")
        # set-level ranking: does the model put metal-bearing textures higher?
        gs = np.array([g[rows == n].mean() for n in names])
        ps = np.array([p[rows == n].mean() for n in names])
        spear = float(np.corrcoef(np.argsort(np.argsort(gs)), np.argsort(np.argsort(ps)))[0, 1])
        res[tag] = dict(
            metal_mae=float(np.abs(p - g).mean()),
            metal_mse=float(((p - g) ** 2).mean()),
            miss_rate=miss,
            false_alarm_rate=fa,
            pred_on_metal=float(p[hi].mean()),
            pred_on_metal_p10=float(np.quantile(p[hi], 0.1)),
            pred_on_nonmetal=float(p[lo].mean()),
            set_level_spearman=spear,
            balanced_mse=float(((pr - tgt) ** 2).mean()),
        )
        r = res[tag]
        print(
            f"{tag:22s}{r['metal_mae']:9.4f}{r['metal_mse']:10.5f}{miss:7.3f}{fa:11.4f}"
            f"{r['pred_on_metal']:13.3f}{r['pred_on_metal_p10']:12.3f}{r['balanced_mse']:9.5f}"
        )
    out = Path(a.out) if a.out else ROOT / "runs" / "metal_metrics.json"
    old = json.loads(out.read_text()) if out.exists() else {}
    old.update(res)
    out.write_text(json.dumps(old, indent=1))
    print("wrote", out)


if __name__ == "__main__":
    main()
