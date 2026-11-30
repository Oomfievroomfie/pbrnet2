"""Is data/gstats.npy row i really the statistics of DT.load_sets()[i]? Check before trusting either."""
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "work"))
from pbrnet import data as DT  # noqa: E402
from pbrnet import infer as INF  # noqa: E402

g = np.load(ROOT / "data" / "gstats.npy")
sets = DT.load_sets()
print("gstats", g.shape, "sets", len(sets))
for i in [0, 1, 37, 100, 200, 383]:
    e = sets[i]
    alb, rough, ao, metal = DT.load_arrays(e)
    img = torch.from_numpy(alb.astype(np.float32) / 255.0).permute(2, 0, 1)
    mine = INF._stats(img, "circular").numpy()
    print(f"row {i:3d} {e['set']:28s} max|diff| {np.abs(mine - g[i]).max():.6f} "
          f"metal mean {float((metal/255.0).mean()):.3f}")
