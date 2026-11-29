"""Reference points for the metric: constant, per-texture-oracle, and per-model conditioning."""
import numpy as np
import torch

from pbrnet import data as DT
from pbrnet import evaluate as EV
from pbrnet import infer as INF
from pbrnet import runs as RUN

TAGS = ("v1_baseline", "v1_msunet", "v1_dilated")


def model_pred(tag, model, cfg, pts):
    if cfg["model"] == "baseline":
        desc = EV._descriptors(pts, "circular")
        out = []
        with torch.no_grad():
            for s in range(0, len(desc), 8192):
                out.append(model.predict(torch.from_numpy(np.asarray(desc[s : s + 8192], dtype=np.float32))).numpy())
        return np.concatenate(out, 0)
    buf, cur = [], None
    with torch.no_grad():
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
    splits = DT.make_splits()
    for spec in ("dev", "hold"):
        pts = EV._points(EV.SPECS[spec], splits)
        tgt = np.concatenate([p["tgt"] for p in pts], 0)
        rows = np.concatenate([[p["entry"]["set"]] * len(p["tgt"]) for p in pts])
        names = list(dict.fromkeys(rows.tolist()))
        c = tgt.mean(0)
        print(f"--- {spec}: {len(tgt)} px, {len(names)} sets")
        print(f"  global constant   MAE {np.round(np.abs(tgt-c).mean(0),4)} MSE {np.round(((tgt-c)**2).mean(0),5)}")
        masks = {n: rows == n for n in names}
        gt_mean = {n: tgt[m].mean(0) for n, m in masks.items()}
        ora_mse = np.mean([((tgt[m] - gt_mean[n]) ** 2).mean(0) for n, m in masks.items()], 0)
        ora_mae = np.mean([np.abs(tgt[m] - gt_mean[n]).mean(0) for n, m in masks.items()], 0)
        print(f"  per-texture oracle MAE {np.round(ora_mae,4)} MSE {np.round(ora_mse,5)}   <- ceiling for material identification alone")
        for tag in TAGS:
            try:
                model, cfg = RUN.load_run(tag)
            except FileNotFoundError:
                continue
            pr = np.clip(model_pred(tag, model, cfg, pts), 0, 1)
            pm = {n: pr[masks[n]].mean(0) for n in names}
            P = np.array([pm[n] for n in names])
            G = np.array([gt_mean[n] for n in names])
            # remove each model's own per-set bias to see how much *conditioning* it has
            resid = np.mean([((pr[masks[n]] - pm[n]) ** 2).mean(0) for n in names], 0)
            print(
                f"  {tag:13s} MAE {np.round(np.abs(pr-tgt).mean(0),4)} MSE {np.round(((pr-tgt)**2).mean(0),5)} | "
                f"pred-vs-gt per-set mean corr {np.corrcoef(P.ravel(), G.ravel())[0,1]:.3f} "
                f"pred spread {np.round(P.std(0),3)} gt spread {np.round(G.std(0),3)}"
            )
            print(f"                per-set-mean-removed MSE {np.round(resid,5)}")


if __name__ == "__main__":
    main()
