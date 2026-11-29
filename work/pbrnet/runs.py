"""Build a model from a run directory (config.json + checkpoint)."""
import json
from pathlib import Path

import torch

from . import models as M

ROOT = Path(__file__).resolve().parent.parent.parent


def build(cfg):
    kw = {}
    if cfg.get("gdim") is not None:
        kw["gdim"] = cfg["gdim"]
    return M.build(cfg["model"], **kw)


def load_run(tag, which="best"):
    run = ROOT / "runs" / tag
    cfg = json.loads((run / "config.json").read_text())
    model = build(cfg)
    model.load_state_dict(torch.load(run / f"{which}.pt"))
    model.eval()
    return model, cfg
