"""Smoke-test the thumbnail model's inference path: full map on a small crop, shapes and ranges only.

The point is that `INF._full_descriptor` assembles the same 891-wide vector the trainer does - hint slots,
669 sampled colours, 27 chroma, 192 thumbnail values - with the thumbnail computed from the image the way
`work/build_thumbs.py:box_thumb` computes it for training. An untrained model is fine here: this checks
wiring, not accuracy.

Usage: python work/smoke_thumb_infer.py [--model descrconvgate_thumb8hint2]
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "work"))
from pbrnet import data as DT  # noqa: E402
from pbrnet import descriptor as D  # noqa: E402
from pbrnet import infer as INF  # noqa: E402
from pbrnet import models as M  # noqa: E402
from pbrnet import runs as RUN  # noqa: E402

SIZES = [(64, 64), (37, 53), (1, 1), (17, 1)]


def main():
    ap = argparse.ArgumentParser()
    source = ap.add_mutually_exclusive_group()
    source.add_argument("--model", default="descrconvgate_thumb8hint2")
    source.add_argument("--run")
    ap.add_argument("--which", choices=("best", "last"), default="best")
    a = ap.parse_args()
    torch.manual_seed(0)
    if a.run:
        model, cfg = RUN.load_run(a.run, a.which)
        a.model = cfg["model"]
    else:
        model = M.build(a.model).eval()
    size = round((model.thumb_dim / 3) ** 0.5)
    print(f"model {a.model}: {model.n_params} parameters, "
          f"thumb_dim={getattr(model, 'thumb_dim', 0)}, pre_end={getattr(model, 'pre_end', None)}")

    sets = {e["set"]: e for e in DT.load_sets()}
    alb, *_ = DT.load_arrays(sets["AM_BP1"])
    img = torch.from_numpy(alb.astype(np.float32) / 255.0).permute(2, 0, 1)

    # the thumbnail the inference path builds must equal the one the pool stores for this set at scale 1
    th = INF._thumb(img, size)
    ref = np.load(DT.DATA / f"thumb{size}.npy")[list(sets).index("AM_BP1"), 0, 0].reshape(1, -1)
    err = float(np.abs(th.numpy() - ref).max())
    print(f"  thumbnail: {tuple(th.shape)}, range [{float(th.min()):.3f}, {float(th.max()):.3f}], "
          f"max|diff| vs cached native plain thumbnail {err:.2e}")
    assert tuple(th.shape) == (1, model.thumb_dim) and err < 2e-3, err

    for h, w in SIZES:
        crop = img[:, :h, :w]
        for mode in ("circular", "replicate"):
            y = INF.full_map(model, crop, mode=mode, hint=0.5)
            assert tuple(y.shape) == (3, h, w), (y.shape, h, w)
            assert torch.isfinite(y).all(), "non-finite output"
            torch.testing.assert_close(y, INF.coarse_map(model, crop, mode=mode, stride=1))
            y2 = INF.coarse_map(model, crop, mode=mode, stride=2, hint=0)
            assert y2.shape == y.shape and torch.isfinite(y2).all() and y2[2].count_nonzero() == 0
            print(f"  {h}x{w} {mode:9s} -> {tuple(y.shape)}  "
                  f"r/ao/m mean {[round(float(y[i].mean()), 3) for i in range(3)]}")
    print("  SMOKE PASS")
    return 0


if __name__ == "__main__":
    sys.exit(main())
