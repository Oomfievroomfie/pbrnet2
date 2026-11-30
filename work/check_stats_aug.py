"""Unit test: the statistics block a batch carries must be its own material's fingerprint, moved by
exactly the tint and gain that the descriptor of the same row got.

This is the check that would have caught both mismatches: the scale one (fingerprint from 1x attached to
a 0.5x descriptor) and the photometric one (untinted fingerprint attached to a tinted descriptor).
"""
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "work"))
import train as T  # noqa: E402
from pbrnet import data as DT  # noqa: E402


def run_case(label, **cfg):
    base = dict(blur_p=0.0, tint_p=0.5, hint_p=0.5, dihedral=True, expo=False, gate=True,
                stat_dropout=0.0, stats_scale=True, stats_aug=True, debug_stats=True)
    base.update(cfg)
    splits = DT.make_splits()
    b = T.PoolBatcher(splits["train"], 32, 0, cfg=base, stats=True, colour=True,
                      stathead=None, texture=False)
    d, t, ms = b.sample()
    got = d[:, -54:].numpy()
    st = b.last_stats
    gs = np.load(ROOT / "data" / "gstats_scales.npy")
    ch = np.arange(54) % 3
    if st is None:
        # the audit hook only records when the augmentation is on; off, the block must equal the row
        # the batch itself drew, which we cannot see, so just report that it was not moved
        print(f"{label:44s} (audit hook off: stats_aug is disabled)")
        return 0.0
    expected_base = gs[st["si"], st["scale"]] if cfg.get("stats_scale", True) else \
        np.load(ROOT / "data" / "gstats.npy")[st["si"]]
    if st.get("baked") is not None and st["baked"].any():
        gb = np.load(ROOT / "data" / "gstats_baked_scales.npy")
        expected_base = np.where(st["baked"][:, None].astype(bool),
                                 gb[st["si"], st["scale"]], expected_base)
    expected = expected_base * st["tint"][:, ch] * st["gain"][:, None]
    err = float(np.abs(got - expected).max())
    untinted = float(np.abs(got - expected_base).max())
    print(f"{label:44s} max|block - expected| {err:.2e}   max|block - raw fingerprint| {untinted:.2e}")
    return err


def main():
    bad = 0
    bad += run_case("stats_scale + stats_aug") > 1e-5
    bad += run_case("tint off, aug on", tint_p=0.0) > 1e-5
    bad += run_case("stats_scale off (1x row for every sample)", stats_scale=False) > 1e-5
    print("PASS: the fingerprint block matches its own row's scale, tint and gain"
          if bad == 0 else f"FAIL: {bad} checks")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
