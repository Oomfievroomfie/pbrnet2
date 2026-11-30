"""Chainmail reads -0.015 in one harness and 0.614 in another. Find out which is the model."""
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "work"))
from pbrnet import data as DT  # noqa: E402
from pbrnet import evaluate as EV  # noqa: E402
from pbrnet import infer as INF  # noqa: E402
from pbrnet import runs as RUN  # noqa: E402
from pbrnet import statpredict as SP  # noqa: E402
from trunk_attrib import base_of  # noqa: E402

NAMES = ["Chainmail003#1K", "Fabric075#1K", "AA3_cauldron"]


def main():
    tag = sys.argv[1] if len(sys.argv) > 1 else "r43_ship"
    torch.set_num_threads(6)
    model, cfg = RUN.load_run(tag)
    model.eval()
    gstats = np.load(ROOT / "data" / "gstats.npy")
    sets = DT.load_sets()
    idx = {e["set"]: i for i, e in enumerate(sets)}
    splits = DT.make_splits()
    pts = EV.points_for("hold", splits)
    lat = EV._descriptors(pts, "circular", True, model.needs_colour, False, hint=0.5)
    lat = EV.with_stats_head(model, lat, pts)
    per = {}
    for p, row in zip(pts, lat):
        per.setdefault(p["entry"]["set"], []).append(row)

    for name in NAMES:
        i = idx[name]
        e = sets[i]
        alb, rough, ao, metal = DT.load_arrays(e)
        H, W = metal.shape
        s = min(320, H, W)
        y0, x0 = (H - s) // 2, (W - s) // 2
        img = torch.from_numpy(alb[y0:y0 + s, x0:x0 + s].astype(np.float32) / 255.0).permute(2, 0, 1)
        stats = torch.from_numpy(gstats[i])[None]
        with torch.no_grad():
            base_map = SP.predict_with_stats(model, img, stats, hint=1.0)[2].numpy()
        x = torch.from_numpy(np.asarray(per[name], dtype=np.float32))
        with torch.no_grad():
            base_pts = base_of(model, x)[:, 2].numpy()
            gate_pts = model.gate(x)[:, 0].numpy()
        print(f"\n{name}  ({W}x{H}, centre crop {s})")
        print(f"  EV holdout points ({len(base_pts)}): base mean {base_pts.mean():+.3f}  "
              f"median {np.median(base_pts):+.3f}  p10 {np.percentile(base_pts, 10):+.3f}  "
              f"p90 {np.percentile(base_pts, 90):+.3f}  gate mean {gate_pts.mean():.3f}")
        print(f"  centre-crop base map ({base_map.size} px): mean {base_map.mean():+.3f}  "
              f"median {np.median(base_map):+.3f}  p10 {np.percentile(base_map, 10):+.3f}  "
              f"p90 {np.percentile(base_map, 90):+.3f}")
        # is the statistics block the same in both harnesses?
        g_pts = x[:, 699:753].numpy()
        print(f"  stats block max|diff| between the two harnesses: "
              f"{np.abs(g_pts - gstats[i][None]).max():.2e}   "
              f"(EV mean {g_pts.mean(0)[:3]} vs gstats {gstats[i][:3]})")
        # what the descriptor looks like at the holdout points vs the crop
        d_pts = x[:, :672].numpy()
        print(f"  descriptor slots 0:6 at holdout points mean {d_pts[:, :6].mean(0)}")


if __name__ == "__main__":
    main()
