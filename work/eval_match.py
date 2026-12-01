"""Does this session's monitor evaluation reproduce the numbers the earlier runs recorded?

Loads a finished run's best.pt and evaluates it exactly as tg_train.py's monitor does, then prints the
same fields the run's curve.json holds for that step.
"""
import json
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "work"))
from pbrnet import data as DT  # noqa: E402
from pbrnet import evaluate as EV  # noqa: E402
from pbrnet import models as M  # noqa: E402

splits = DT.make_splits()
for tag in ("r48_long", "r46_expo", "r49_gpu"):
    ck = ROOT / "runs" / tag / "best.pt"
    if not ck.exists():
        print(f"{tag}: no best.pt")
        continue
    model = M.build("descrconvgate_stat9hint2st2")
    model.load_state_dict(torch.load(ck, map_location="cpu", weights_only=True))
    model.eval()
    res = EV.evaluate(model, "mon", splits)
    curve = json.loads((ROOT / "runs" / tag / "curve.json").read_text())
    rec = next((r for r in curve if r["mse_all"] == min(x["mse_all"] for x in curve)), curve[-1])
    print(f"{tag}: re-evaluated mse_all={res['mse_all']:.5f} metal={res['mse'][2]:.5f} "
          f"macro={res['macro_mse_all']:.5f}")
    print(f"{'':{len(tag)}}s   curve best  mse_all={rec['mse_all']:.5f} metal={rec['mse'][2]:.5f} "
          f"macro={rec['macro_mse_all']:.5f} at step {rec['step']}")
    print(f"{'':{len(tag)}}s   curve final mse_all={curve[-1]['mse_all']:.5f} "
          f"metal={curve[-1]['mse'][2]:.5f} macro={curve[-1]['macro_mse_all']:.5f}")
