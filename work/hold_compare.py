"""Hold-split comparison for the runs in question, per channel, from the harness's own evaluator."""
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "work"))
from pbrnet import data as DT  # noqa: E402
from pbrnet import evaluate as EV  # noqa: E402
from pbrnet import models as M  # noqa: E402

splits = DT.make_splits()
print(f"{'run':14s} {'r':>8s} {'ao':>8s} {'m':>8s} {'mean':>8s} {'metalMAE':>9s} {'rMAE':>7s} {'aoMAE':>7s}")
for tag in sys.argv[1:] or ["r46_expo", "r48_long", "r49_gpu"]:
    ck = ROOT / "runs" / tag / "best.pt"
    if not ck.exists():
        print(f"{tag:14s} missing")
        continue
    model = M.build("descrconvgate_stat9hint2st2")
    model.load_state_dict(torch.load(ck, map_location="cpu", weights_only=True))
    model.eval()
    res = EV.evaluate(model, "hold", splits)
    mse = res["mse"]
    mae = res.get("mae")
    print(f"{tag:14s} {mse[0]:8.5f} {mse[1]:8.5f} {mse[2]:8.5f} {sum(mse) / 3:8.5f} "
          f"{mae[2]:9.4f} {mae[0]:7.4f} {mae[1]:7.4f}")
