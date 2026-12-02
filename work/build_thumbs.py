"""Per-set, per-scale, per-bake 8x8 box thumbnails of the albedo, as *values* rather than statistics.

Why this shape and not the 54-number summary: a statistic (a mean, a std) cannot be moved by a per-pixel
augmentation function - there is no rule that turns a mean of x into the mean of f(x) for a nonlinear or
clipping f. A thumbnail is a small *image*, so the one per-pixel augmentation function the samples already
get applies to it directly and identically, with no algebra anywhere in the pipeline.

Clipping and gamma do not commute with pooling. Applying them to box means is an approximation that
can vary with the within-box pixel distribution. Use `--gap` to measure this discrepancy.

Layout: (nsets, nscale, nbake, S, S, 3) float16, one file per S. 404 sets x 3 scales x 2 bakes x 8x8x3
= 1.9 MB at S=8.

Usage: python work/build_thumbs.py [--size 8] [--gap]
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "work"))
from pbrnet import data as DT  # noqa: E402
from build_pool import COUNT  # noqa: E402


def box_thumb(a, size):
    """(h, w, 3) float -> (size, size, 3) box means, edge blocks inclusive of the remainder."""
    h, w = a.shape[:2]
    ys = np.linspace(0, h, size + 1).astype(int)
    xs = np.linspace(0, w, size + 1).astype(int)
    t = np.empty((size, size, 3), np.float32)
    for i in range(size):
        for j in range(size):
            blk = a[ys[i]:max(ys[i + 1], ys[i] + 1), xs[j]:max(xs[j + 1], xs[j] + 1)]
            t[i, j] = blk.mean((0, 1))
    return t


def down(a, s):
    if s == 1:
        return a
    h, w = a.shape[:2]
    h2, w2 = max(1, h // s), max(1, w // s)
    a = a[:h2 * s, :w2 * s]
    return a.reshape(h2, s, w2, s, -1).mean((1, 3))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--size", type=int, default=8)
    ap.add_argument("--gap", action="store_true", help="measure the augmentation-commutation gap once")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    S = a.size
    if S <= 0:
        ap.error("--size must be positive")
    out = Path(a.out) if a.out else DT.DATA / f"thumb{S}.npy"
    sets = DT.load_sets()
    thumbs = np.zeros((len(sets), 3, 2, S, S, 3), np.float32)
    for i, e in enumerate(sets):
        alb, _, ao, _ = DT.load_arrays(e)
        base = alb.astype(np.float32) / 255.0
        ao = ao.astype(np.float32)[..., None] / 255.0
        for si, s in enumerate(COUNT):
            scaled = down(base, s)
            thumbs[i, si, 0] = box_thumb(scaled, S)
            thumbs[i, si, 1] = box_thumb(scaled * down(ao, s), S)
        if i % 100 == 0:
            print(f"  {i}/{len(sets)}", flush=True)
    np.save(out, thumbs.astype(np.float16))
    print(f"wrote {out}  {thumbs.shape}  {out.stat().st_size / 1e6:.1f} MB  ({S}x{S} thumbnails)")

    if a.gap:
        # Compare the training approximation with the thumbnail of the transformed image.
        gaps = []
        for e in sets[:24]:
            alb, *_ = DT.load_arrays(e)
            base = alb.astype(np.float32) / 255.0
            thumb = box_thumb(base, S)
            for gain, gam in ((1.0, 1.4), (1.0, 1.8), (1.3, 1.0), (1.5, 1.8)):
                f = lambda x: np.clip(np.clip(x * gain, 0, 1) ** gam, 0, 1)
                aug_then_box = box_thumb(f(base), S)
                box_then_aug = f(thumb)
                gaps.append(float(np.abs(aug_then_box - box_then_aug).mean()))
        print(f"  augmentation-commutation gap over 24 sets x 4 transforms: "
              f"mean {np.mean(gaps):.4f}  max {np.max(gaps):.4f} (thumbnail values are in [0,1])")
    return 0


if __name__ == "__main__":
    sys.exit(main())
