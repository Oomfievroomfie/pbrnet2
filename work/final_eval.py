"""Final evaluation of a trained run on the material-disjoint dev and holdout splits."""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

from pbrnet import data as DT
from pbrnet import evaluate as EV
from pbrnet import infer as INF
from pbrnet import models as M
from pbrnet import runs as RUN

ROOT = Path(__file__).resolve().parent.parent


def load_run(tag, which="best"):
    return RUN.load_run(tag, which)



def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tags", nargs="+", required=True)
    ap.add_argument("--which", default="best")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    splits = DT.make_splits()
    t0 = time.perf_counter()
    EV.build_descriptor_cache(["dev", "hold"], splits)
    print(f"descriptor caches ready in {time.perf_counter()-t0:.1f}s", flush=True)
    res = {}
    for tag in a.tags:
        try:
            model, cfg = load_run(tag, a.which)
        except FileNotFoundError:
            print("missing", tag)
            continue
        t0_model = time.perf_counter()
        dev = EV.evaluate(model, "dev", splits)
        hold = EV.evaluate(model, "hold", splits)
        r = dict(
            tag=tag,
            model=cfg["model"],
            n_params=model.n_params,
            which=a.which,
            dev=dev,
            hold=hold,
            train_wall=cfg.get("wall"),
            budget=cfg.get("budget"),
            steps=cfg.get("steps"),
            px_per_step=cfg.get("px_per_step"),
            lr=cfg.get("lr"),
            beta=cfg.get("beta"),
            loss=cfg.get("loss"),
            crop=cfg.get("crop"),
            bs=cfg.get("bs"),
            eval_time=time.perf_counter() - t0_model,
        )
        res[tag] = r
        print(
            f"{tag:14s} {cfg['model']:9s} p={model.n_params:7,} "
            f"dev mae={[round(x,4) for x in dev['mae']]} mse={[round(x,5) for x in dev['mse']]} | "
            f"hold mae={[round(x,4) for x in hold['mae']]} mse={[round(x,5) for x in hold['mse']]}"
        )
    out = Path(a.out) if a.out else ROOT / "runs" / "final_results.json"
    old = json.loads(out.read_text()) if out.exists() else {}
    old.update(res)
    out.write_text(json.dumps(old, indent=1))
    print("wrote", out)


if __name__ == "__main__":
    main()



