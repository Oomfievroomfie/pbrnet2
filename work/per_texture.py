"""Per-pixel error of two images, per texture, for a list of runs. No cross-image statistics."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from pbrnet import data as DT
from pbrnet import infer as INF
from pbrnet import runs as RUN

ROOT = Path(__file__).resolve().parent.parent


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tags", nargs="+", required=True)
    ap.add_argument("--textures", nargs="+", required=True)
    ap.add_argument("--channel", type=int, default=2)
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    torch.set_num_threads(6)
    models = [(t, RUN.load_run(t)[0]) for t in a.tags]
    sets = {s["set"]: s for s in DT.load_sets()}
    res = {}
    print(f"{'texture':28s}" + "".join(f"{t[:22]:>24s}" for t, _ in models))
    for tex in a.textures:
        e = sets[tex]
        alb, rough, ao, metal = DT.load_arrays(e)
        img = torch.from_numpy(alb.astype(np.float32) / 255.0).permute(2, 0, 1)
        gt = np.stack([rough, ao, metal], -1).astype(np.float32)[..., a.channel] / 255.0
        row = f"{tex:28s}"
        res[tex] = {}
        for t, m in models:
            y = INF.full_map(m, img, mode="circular").permute(1, 2, 0).numpy()[..., a.channel]
            d = y - gt
            res[tex][t] = dict(mae=float(np.abs(d).mean()), mse=float((d ** 2).mean()))
            row += f"{res[tex][t]['mae']:13.4f}/{res[tex][t]['mse']:9.5f}"
        print(row)
    out = Path(a.out) if a.out else ROOT / "runs" / "per_texture_error.json"
    old = json.loads(out.read_text()) if out.exists() else {}
    old.update(res)
    out.write_text(json.dumps(old, indent=1))
    print("wrote", out)


if __name__ == "__main__":
    main()
