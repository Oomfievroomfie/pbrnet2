"""Per-pixel error between the GT pane and each model pane of an already-rendered sheet.

No model inference: reads the comparison sheets work/cmp.py and work/look.py already wrote.
Pane 0 is GT, panes 1..n are the models in the order given on the command line.
"""
import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
LOOK = ROOT / "look"


def panes(path, width):
    im = np.asarray(Image.open(path).convert("L"), dtype=np.float32) / 255.0
    h, w = im.shape
    n = w // width
    out = []
    for i in range(n):
        out.append(im[30:, i * width : (i + 1) * width])  # skip the 26 px label bar
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sheets", nargs="+", required=True)
    ap.add_argument("--width", type=int, default=512)
    a = ap.parse_args()
    res = {}
    for name in a.sheets:
        p = LOOK / name
        if not p.exists():
            print("missing", p)
            continue
        ps = panes(p, a.width)
        gt = ps[0]
        h = min(x.shape[0] for x in ps)
        gt = gt[:h]
        line = f"{name:44s}"
        res[name] = {}
        for i, pane in enumerate(ps[1:], start=1):
            d = pane[:h] - gt
            mae, mse = float(np.abs(d).mean()), float((d * d).mean())
            res[name][i] = dict(mae=mae, mse=mse)
            line += f"  pane{i} {mae:.4f}/{mse:.5f}"
        print(line)
    (LOOK / "pane_error.json").write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
