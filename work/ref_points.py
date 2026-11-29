"""Reference points on the new sample-level subsets: constant predictor and per-texture oracle."""
import json
from pathlib import Path

import numpy as np

from pbrnet import data as DT
from pbrnet import evaluate as EV

ROOT = Path(__file__).resolve().parent.parent


def main():
    splits = DT.make_splits()
    out = {}
    for spec in ("mon", "dev", "hold"):
        pts = EV._points(EV.SPECS[spec], splits)
        tgt = np.concatenate([p["tgt"] for p in pts], 0)
        rows = np.concatenate([[p["entry"]["set"]] * len(p["tgt"]) for p in pts])
        names = list(dict.fromkeys(rows.tolist()))
        c = tgt.mean(0)
        masks = {n: rows == n for n in names}
        gt_mean = {n: tgt[m].mean(0) for n, m in masks.items()}
        ora_mse = np.mean([((tgt[m] - gt_mean[n]) ** 2).mean(0) for n, m in masks.items()], 0)
        ora_mae = np.mean([np.abs(tgt[m] - gt_mean[n]).mean(0) for n, m in masks.items()], 0)
        out[spec] = dict(
            n=int(len(tgt)),
            sets=len(names),
            const_mae=np.abs(tgt - c).mean(0).tolist(),
            const_mse=((tgt - c) ** 2).mean(0).tolist(),
            oracle_mae=ora_mae.tolist(),
            oracle_mse=ora_mse.tolist(),
        )
        print(
            f"{spec:5s} px={len(tgt):7d} sets={len(names):3d}  "
            f"const MAE {np.round(np.abs(tgt-c).mean(0),4)} MSE {np.round(((tgt-c)**2).mean(0),5)}   "
            f"oracle MAE {np.round(ora_mae,4)} MSE {np.round(ora_mse,5)}"
        )
    (ROOT / "runs" / "reference_points.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
