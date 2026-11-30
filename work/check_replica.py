"""Sanity check: does trunk_attrib.base_of reproduce model.predict exactly?

If it does not, every ablation number in trunk_attrib.py is measuring my own arithmetic rather than the
model's.
"""
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "work"))
from pbrnet import data as DT  # noqa: E402
from pbrnet import evaluate as EV  # noqa: E402
from pbrnet import runs as RUN  # noqa: E402
from trunk_attrib import base_of, blocks  # noqa: E402


def main():
    tag = sys.argv[1] if len(sys.argv) > 1 else "r43_ship"
    torch.set_num_threads(6)
    model, cfg = RUN.load_run(tag)
    model.eval()
    print(f"{tag}: {cfg['model']}; expected input width {model.trunk[0].in_features}")
    print("blocks:", blocks(model))
    splits = DT.make_splits()
    pts = EV.points_for("hold", splits)
    lat = EV._descriptors(pts, "circular", True, model.needs_colour, False, hint=0.5)
    lat = EV.with_stats_head(model, lat, pts)
    x = torch.from_numpy(np.asarray(lat[:4096], dtype=np.float32))
    print(f"descriptor matrix {x.shape}")
    with torch.no_grad():
        real = model.predict(x).numpy()
        mine = base_of(model, x)
        gate = model.gate(x).numpy() * 0 + model.gate(x).numpy()
    mine_gated = np.clip(mine.numpy() * gate, 0, 1)
    print(f"  real predict, metalness mean {real[:, 2].mean():.4f}")
    print(f"  my base * my gate, metalness mean {mine_gated[:, 2].mean():.4f}")
    print(f"  max|diff| {np.abs(real - mine_gated).max():.3e}  "
          f"metalness max|diff| {np.abs(real[:, 2] - mine_gated[:, 2]).max():.3e}")
    # per-material means, so a mismatch is not hidden by averaging
    d = np.abs(real[:, 2] - mine_gated[:, 2])
    print(f"  pixels with |diff| > 1e-3: {int((d > 1e-3).sum())} of {len(d)}")


if __name__ == "__main__":
    main()
