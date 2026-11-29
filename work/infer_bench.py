"""Inference cost at 2K x 2K: wall clock and peak resident memory, per model."""
import argparse
import json
import os
import time
from pathlib import Path

import numpy as np
import psutil
import torch

from pbrnet import data as DT
from pbrnet import infer as INF
from pbrnet import models as M
from pbrnet import runs as RUN

ROOT = Path(__file__).resolve().parent.parent


def rss_mb():
    return psutil.Process(os.getpid()).memory_info().rss / 2**20


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs="*", default=[])
    ap.add_argument("--models", nargs="*", default=[])
    ap.add_argument("--size", type=int, default=2048)
    ap.add_argument("--tile", type=int, default=512)
    a = ap.parse_args()
    torch.set_num_threads(6)
    S = a.size
    rng = np.random.default_rng(0)
    # a synthetic but plausible image: tiled real texture at the requested resolution
    sets = {s["set"]: s for s in DT.load_sets()}
    alb, *_ = DT.load_arrays(sets["PavingStones148#1K"])
    reps = S // 1024 + 1
    big = np.tile(alb, (reps, reps, 1))[:S, :S]
    img = torch.from_numpy(big.astype(np.float32) / 255.0).permute(2, 0, 1).contiguous()
    print(f"input {tuple(img.shape)} ({S*S/1e6:.1f} Mpx)")
    out = {}
    todo = [(t, None) for t in a.runs] + [(None, m) for m in a.models]
    for tag, mname in todo:
        if tag:
            model, cfg = RUN.load_run(tag)
            label = f"{tag}"
        else:
            model = M.build(mname)
            model.eval()
            label = mname
        model.eval()
        base = rss_mb()
        t0 = time.perf_counter()
        with torch.no_grad():
            y = INF.full_map(model, img, mode="circular", tile=a.tile)
        dt = time.perf_counter() - t0
        peak = rss_mb()
        out[label] = dict(
            model=cfg["model"] if tag else mname,
            params=model.n_params,
            seconds=dt,
            mpix_per_s=S * S / dt / 1e6,
            rss_before_mb=base,
            rss_peak_mb=peak,
            out_range=[float(y.min()), float(y.max())],
        )
        print(f"{label:22s} {dt:7.2f}s  {S*S/dt/1e6:6.2f} Mpx/s  rss {base:7.0f} -> {peak:7.0f} MB")
        del y
    p = ROOT / "runs" / "inference_cost.json"
    old = json.loads(p.read_text()) if p.exists() else {}
    old.update(out)
    p.write_text(json.dumps(old, indent=1))
    print("wrote", p)


if __name__ == "__main__":
    main()
