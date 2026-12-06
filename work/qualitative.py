"""Fixed qualitative check on materials that are in no split at all (train/dev/holdout)."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from pbrnet import data as DT
from pbrnet import infer as INF
from pbrnet import models as M
from pbrnet import runs as RUN

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "runs" / "qual"


def to_img(a):
    return (np.clip(a, 0, 1) * 255 + 0.5).astype(np.uint8)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tags", nargs="+", required=True)
    ap.add_argument("--size", type=int, default=512)
    ap.add_argument("--sets", nargs="*", default=None,
                    help="restrict to these set names (default: every set in splits['qual'])")
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    splits = DT.make_splits()
    models = {}
    for tag in a.tags:
        m, _ = RUN.load_run(tag)
        models[tag] = m

    for e in splits["qual"]:
        if a.sets and e["set"] not in a.sets:
            continue
        alb, rough, ao, metal = DT.load_arrays(e)
        H, W = rough.shape
        S = min(a.size, H, W)
        y0, x0 = (H - S) // 2, (W - S) // 2
        img = torch.from_numpy(alb.astype(np.float32) / 255.0).permute(2, 0, 1)
        sub = img[:, y0 : y0 + S, x0 : x0 + S].contiguous()
        gt = np.stack(
            [rough[y0 : y0 + S, x0 : x0 + S], ao[y0 : y0 + S, x0 : x0 + S], metal[y0 : y0 + S, x0 : x0 + S]],
            -1,
        ).astype(np.float32) / 255.0
        rows = [to_img(sub.permute(1, 2, 0).numpy()), to_img(gt)]
        errs = {}
        for tag, m in models.items():
            pred = INF.full_map(m, sub, mode="circular", tile=256)
            p = pred.permute(1, 2, 0).numpy()
            rows.append(to_img(p))
            rows.append(to_img(np.abs(p - gt) * 4.0))
            errs[tag] = [float(np.abs(p[..., i] - gt[..., i]).mean()) for i in range(3)]
        sep = np.full((6, S, 3), 128, np.uint8)
        mont = np.concatenate([x for r in rows for x in (r, sep)][:-1], 0)
        name = e["set"].replace("#", "_").replace(" ", "_")
        Image.fromarray(mont).save(OUT / f"{name}.png")
        print(name, json.dumps({k: [round(v, 4) for v in vv] for k, vv in errs.items()}))
    print("order: albedo | GT(r,a,m) | then per tag: pred, 4x|err|")
    print("wrote", OUT)


if __name__ == "__main__":
    main()

