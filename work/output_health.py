"""Is a checkpoint saturated, constant, or actually predicting? Read the output distribution.

A frozen monitor value across many evaluations has three boring explanations that look identical from the
outside: the state dict handed to the torch model stopped changing, the outputs are pinned at a clamp, or
the outputs are constant. This prints the derivative proxy (p(1-p) at the model's own outputs), the dead
fraction, and the spread, on the canary pair and on a training texture.

Usage: python work/output_health.py <tag> [<tag> ...]
"""
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "work"))
import memo_diag as MD  # noqa: E402
from pbrnet import data as DT  # noqa: E402
from pbrnet import infer as INF  # noqa: E402
from pbrnet import runs as RUN  # noqa: E402


def report(tag, name, y):
    """y [3, h, w]. Dead fraction = d out/d logit below 1e-3 for a sigmoid-like head at 1.2 s - 0.1."""
    out = y.reshape(3, -1).numpy()
    # invert the scaled sigmoid: p = (y + 0.1) / 1.2, derivative 1.2 p (1 - p)
    p = np.clip((out + 0.1) / 1.2, 1e-6, 1 - 1e-6)
    d = 1.2 * p * (1 - p)
    dead = float((d < 1e-3).mean() * 100)
    print(f"  {tag:9s} {name:14s} mean r/ao/m "
          f"{[round(float(out[i].mean()), 3) for i in range(3)]}  "
          f"sd {[round(float(out[i].std()), 3) for i in range(3)]}  "
          f"d out/dlogit min {float(d.min()):.2e}  dead {dead:.1f}%  "
          f"clamped {float(((out <= 0.001) | (out >= 0.999)).mean() * 100):.1f}%")


def main():
    tags = sys.argv[1:] or ["th8_s0"]
    sets = {e["set"]: e for e in DT.load_sets()}
    imgs = {}
    for n in ("AM_BP1", "AM_BP3", "AA3_cauldron"):
        alb, *_ = DT.load_arrays(sets[n])
        imgs[n] = torch.from_numpy(alb.astype(np.float32) / 255.0).permute(2, 0, 1)
    for tag in tags:
        model, cfg = RUN.load_run(tag)
        print(f"{tag}: {cfg.get('model')} seed={cfg.get('seed')} steps={cfg.get('steps')}")
        for n, img in imgs.items():
            y = INF.full_map(model, img, mode="circular", hint=0.5)
            report(tag, n, y)
        # the same pixels twice, to catch a state that is not being updated
        y1 = INF.full_map(model, imgs["AA3_cauldron"], mode="circular", hint=0.5)
        y2 = INF.full_map(model, imgs["AA3_cauldron"], mode="circular", hint=0.5)
        print(f"  determinism: max|y1 - y2| {float((y1 - y2).abs().max()):.2e}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
