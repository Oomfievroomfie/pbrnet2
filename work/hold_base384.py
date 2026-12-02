"""Holdout metrics restricted to the original 384 sets, so checkpoints trained on different catalogues
are compared on the same population.

The reporting specs draw from every set in the catalogue; after merging 20 curated sets into inputs/ the
population changed, and r51_1b never saw those 20. This rebuilds the hold point list with only the base sets
and evaluates both checkpoints on it.
"""
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "work"))
from pbrnet import data as DT  # noqa: E402
from pbrnet import evaluate as EV  # noqa: E402
from pbrnet import models as M  # noqa: E402

splits = DT.make_splits()
base = {e["set"] for e in DT.load_sets() if not e["set"].startswith(("APHX_", "AOGA_"))}
print(f"{len(base)} base sets, {len(DT.load_sets())} in the catalogue")
pts_all = EV._points(EV.SPECS["hold"], splits)
pts = [p for p in pts_all if p["entry"]["set"] in base]
extra = [p for p in pts_all if p["entry"]["set"] not in base]
print(f"hold points: {len(pts_all)} total, {len(pts)} on base sets, {len(extra)} on the 20 new ones")

print(f"{'run':10s} {'model':28s} {'r':>8s} {'ao':>8s} {'m':>8s} {'mean':>8s} {'metalMAE':>9s} {'n':>7s}")
for tag in sys.argv[1:] or ["r51_1b", "r52_cat"]:
    # build the architecture the checkpoint actually was: reading it from the run's config is the only way
    # this works for more than one architecture (a hard-coded class silently mis-loads a different one)
    import json
    cfg = json.loads((ROOT / "runs" / tag / "config.json").read_text())
    m = M.build(cfg["model"])
    m.load_state_dict(torch.load(ROOT / "runs" / tag / "best.pt", map_location="cpu",
                                 weights_only=True))
    m.eval()
    res = EV.evaluate(m, "hold", splits, points=pts)
    mse = res["mse"]
    print(f"{tag:10s} {cfg['model'][:28]:28s} {mse[0]:8.5f} {mse[1]:8.5f} {mse[2]:8.5f} "
          f"{sum(mse) / 3:8.5f} {res['mae'][2]:9.4f} {res['n']:7d}")
