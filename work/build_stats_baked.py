"""Per-set fingerprint of the AO-baked albedo, and the layout of the 54 numbers, asserted.

Half of every batch is trained on `albedo * AO` instead of the albedo (build_pool.py `use_baked`), but the
fingerprint attached to those samples was the plain albedo's. This writes the matching table.

Also documents the layout that `build_stats.py` produces, because two of my scripts got it wrong:
  per level, [mean r, mean g, mean b, std r, std g, std b], nine levels, so
  level = j // 6, channel = j % 3, is_std = (j % 6) >= 3.

Usage: python work/build_stats_baked.py [--selftest]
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

OUT = ROOT / "data" / "gstats_baked_scales.npy"


def label(j):
    return f"L{j // 6}.{'rgb'[j % 3]}.{'std' if (j % 6) >= 3 else 'mean'}"


def stats_of_baked(alb_u8, ao_u8, s=1):
    t = torch.from_numpy(np.ascontiguousarray(alb_u8.astype(np.float32) / 255.0)).permute(2, 0, 1)[None]
    # AO is a single channel (H, W); broadcast it over the three albedo channels
    o = torch.from_numpy(np.ascontiguousarray(ao_u8.astype(np.float32) / 255.0))[None, None]
    assert t.shape[2:] == o.shape[2:], (t.shape, o.shape)   # (1,3,H,W) * (1,1,H,W)
    if s > 1:
        t = torch.nn.functional.avg_pool2d(t, s)
        o = torch.nn.functional.avg_pool2d(o, s)
    return stats_from_image(t * o).numpy()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--selftest", action="store_true")
    a = ap.parse_args()
    sets = DT.load_sets()
    print("layout check: " + ", ".join(label(j) for j in range(6)) + " ...")
    if a.selftest:
        e = sets[0]
        alb, rough, ao, metal = DT.load_arrays(e)
        t = torch.from_numpy(alb.astype(np.float32) / 255.0).permute(2, 0, 1)[None]
        from build_stats import stats_from_image as sf
        s = sf(t).numpy()
        mine = np.stack([t[:, c].mean().item() for c in range(3)] + [t[:, c].std().item() for c in range(3)])
        d = np.abs(s[:6] - mine).max()
        print(f"  first six numbers vs direct mean(r,g,b), std(r,g,b): max|diff| {d:.2e}")
        assert d < 1e-5, d
        sb = stats_of_baked(alb, ao)
        print(f"  baked fingerprint differs from plain by "
              f"{np.abs(sb - s).mean():.4f} on average (plain mean {np.abs(s).mean():.4f})")
        print("selftest ok")
        return 0

    out = np.zeros((len(sets), 3, 54), dtype=np.float32)
    t0 = time.perf_counter()
    for i, e in enumerate(sets):
        alb, rough, ao, metal = DT.load_arrays(e)
        for k, s in enumerate((1, 2, 4)):
            out[i, k] = stats_of_baked(alb, ao, s)
        if (i + 1) % 64 == 0:
            print(f"  {i + 1}/{len(sets)}  {time.perf_counter() - t0:.0f}s", flush=True)
    np.save(OUT, out)
    print(f"wrote {OUT} {out.shape} in {time.perf_counter() - t0:.0f}s")
    return 0


if __name__ == "__main__":
    sys.exit(main())
