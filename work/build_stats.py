"""Per-texture global octave statistics: a non-leaky whole-image material fingerprint.

9 octaves x 3 channels x (mean, std) computed over the whole texture at native resolution.
Cheap, exact, and available at inference time (it is a function of the input image only).
"""
import json
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from pbrnet import data as DT  # noqa: E402
from pbrnet import descriptor as D  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent


def stats_from_image(img, mode="circular", ext=D.EXT):
    """img [1,3,H,W] in [0,1] -> [54] float tensor."""
    H, W = img.shape[-2:]
    e = D.extend_img(img, mode, ext)
    pyr = D.build_pyramid(e, mode)
    feats = []
    for lv in pyr:
        core = lv[:, :, ext : ext + H, ext : ext + W]
        feats.append(core.mean((2, 3)))
        feats.append(core.std((2, 3), unbiased=False).clamp_min(1e-4))
    return torch.cat(feats, 1)[0]


def main():
    out = ROOT / "data" / "gstats.npy"
    sets = json.loads((ROOT / "data" / "sets.json").read_text())
    rows = []
    for i, e in enumerate(sets):
        alb, *_ = DT.load_arrays(e)
        img = torch.from_numpy(alb.astype(np.float32) / 255.0).permute(2, 0, 1)[None]
        rows.append(stats_from_image(img).numpy())
        if i % 50 == 0:
            print(i, len(sets), flush=True)
    np.save(out, np.stack(rows).astype(np.float32))
    print("wrote", out, np.stack(rows).shape)


if __name__ == "__main__":
    main()

