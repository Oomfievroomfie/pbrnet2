"""The statistics the gate reads, at the same three scales the descriptor pool was built at.

`build_pool.py` samples every material at 1x, 0.5x and 0.25x (box downscales, counts 1000/500/250, with
the targets averaged the same way), so the descriptor half of a training example is scale-augmented.
The fingerprint half was not: one native-resolution row per material was attached to all three scales.
That is a pair that cannot occur at inference, where the 54 numbers are always computed from the image
that is actually being processed - so a 0.5x sample was trained against a fingerprint that belongs to a
2x larger image.

This writes data/gstats_scales.npy of shape (384, 3, 54): the fingerprint of the material at native,
half and quarter size, computed exactly as inference would compute it for an image of that size.

Usage: python work/build_stats_scales.py [--selftest] [--limit N]
"""
import argparse
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "work"))
from build_stats import stats_from_image  # noqa: E402
from pbrnet import data as DT  # noqa: E402

OUT = ROOT / "data" / "gstats_scales.npy"
SCALES = (1, 2, 4)


def stats_at(alb_u8, s):
    t = torch.from_numpy(alb_u8.astype(np.float32) / 255.0).permute(2, 0, 1)[None]
    if s > 1:
        t = torch.nn.functional.avg_pool2d(t, s)
    return stats_from_image(t).numpy()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args()

    sets = DT.load_sets()
    if a.limit:
        sets = sets[: a.limit]
    if a.selftest:
        e = next(s for s in sets if s["set"] == "Chainmail003#1K")
        alb, *_ = DT.load_arrays(e)
        native = np.load(ROOT / "data" / "gstats.npy")
        i = [k["set"] for k in DT.load_sets()].index("Chainmail003#1K")
        t0 = time.perf_counter()
        s1 = stats_at(alb, 1)
        dt = time.perf_counter() - t0
        d = np.abs(s1 - native[i]).max()
        print(f"  native recompute matches data/gstats.npy row {i}: max|diff| {d:.6f}  ({dt * 1000:.0f} ms)")
        assert d < 1e-4, d
        for s in (2, 4):
            xs = stats_at(alb, s)
            print(f"  scale 1/{s}: std features mean {np.mean(xs[1::2]):.4f} "
                  f"(native {np.mean(s1[1::2]):.4f}), mean features mean {np.mean(xs[0::2]):.4f} "
                  f"(native {np.mean(s1[0::2]):.4f})")
        print(f"  full pass would be about {dt * 3 * len(DT.load_sets()) / 60:.1f} min")
        print("selftest ok")
        return 0

    out = np.zeros((len(DT.load_sets()), len(SCALES), 54), dtype=np.float32)
    t0 = time.perf_counter()
    for i, e in enumerate(DT.load_sets()):
        alb, *_ = DT.load_arrays(e)
        for k, s in enumerate(SCALES):
            out[i, k] = stats_at(alb, s)
        if (i + 1) % 32 == 0:
            print(f"  {i + 1}/{len(DT.load_sets())}  {time.perf_counter() - t0:.0f}s", flush=True)
    np.save(OUT, out)
    print(f"wrote {OUT} {out.shape} in {time.perf_counter() - t0:.0f}s")
    return 0


if __name__ == "__main__":
    sys.exit(main())
