"""Build a model from a run directory (config.json + checkpoint)."""
import json
from pathlib import Path

import torch

from . import models as M

ROOT = Path(__file__).resolve().parent.parent.parent


def build(cfg, state=None):
    kw = {}
    if cfg.get("ch") and cfg.get("model") == "blockunet_valid":
        kw["ch"] = tuple(cfg["ch"])
    if cfg.get("gdim") is not None:
        kw["gdim"] = cfg["gdim"]
    if cfg.get("raw_head"):
        kw["raw_head"] = True
    if cfg.get("model") == "blockunet_valid" and cfg.get("bands"):
        kw["bands"] = cfg["bands"]
    if cfg.get("model") == "blockunet_valid" and cfg.get("stats"):
        kw["stats"] = True
    if cfg.get("model") == "descrblock":
        kw["local"] = cfg.get("local", True)
        kw["gate"] = cfg.get("gate", True)
    if cfg.get("model") == "blockunet_valid" and cfg.get("desc"):
        kw["desc"] = True
    cls = M.REGISTRY[cfg["model"]]
    if state is not None and issubclass(cls, (M.DescrConvGateThumb8Hint2, M.DescrConvGateStat9)):
        kw["head_state"] = state
    return M.build(cfg["model"], **kw)


def load_run(tag, which="best"):
    run = ROOT / "runs" / tag
    cfg = json.loads((run / "config.json").read_text())
    state = torch.load(run / f"{which}.pt", map_location="cpu", weights_only=True)
    model = build(cfg, state)
    model.load_state_dict(state)
    model.eval()
    return model, cfg






