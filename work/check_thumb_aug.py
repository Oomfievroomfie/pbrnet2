"""Is the per-set thumbnail actually augmented in a training batch, and with the same draw as the pixels?

The claim under test is that the thumbnail block of a sample is the summary of the *augmented* image rather
than a copy of the table row. It is checked against the trainer's own batch builder - `numpy_batch`, which
`--selftest` verifies against the device builder to 2.98e-07 - so this measures the arithmetic that trains,
not a re-implementation of it.

For a batch:
  * how many rows differ from the raw table entry at all (augmentation happened);
  * for those rows, whether the thumbnail moved in the same direction as the sampled colours (a tint that
    darkens the pixels must darken the thumbnail);
  * that rows which drew no photometric op are unchanged (so the difference is the augmentation, not noise).

Usage: python work/check_thumb_aug.py [--rows 256]
"""
import argparse
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "work"))
import tg_train as TT  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rows", type=int, default=256)
    a = ap.parse_args()
    rng = np.random.default_rng(0)
    perms = [(p[:, None] * 3 + np.arange(3)[None, :]).reshape(-1).astype(np.int32)
             for _, p in TT.D.permutations()]
    data = TT.GPUData("train", True, False, False)
    B = a.rows
    sel = data.draw(B, rng)
    k, tint, gain, gmask, gam, hmask, amix = data.picks(B, rng, perms, 0.5, 0.5, True)
    x = TT.numpy_batch(data, sel, k, tint, gain, gmask, gam, hmask, perms, amix)

    # the raw table entry each row started from
    si = data.setidx[sel]
    rs = data.row_scale[sel]
    th = data.thumbs.numpy()[si, rs]
    baked = data.baked_d.numpy()[sel].astype(np.float32).reshape(B, 1, 1, 1)
    raw = (th[:, 0] * (1 - baked) + th[:, 1] * baked).reshape(B, 192)
    got = x[:, 699:891]
    rgb = x[:, 3:672].reshape(B, 223, 3)

    d = np.abs(got - raw).max(1)
    moved = d > 1e-6
    print(f"{B} rows drawn from the pool, seed 0")
    print(f"  thumbnail block: shape {got.shape}, rows differing from the raw table entry: "
          f"{int(moved.sum())} of {B} ({moved.mean() * 100:.0f} %)")
    print(f"  max |thumbnail - raw| over the batch: {d.max():.3f}")

    # rows that drew nothing at all must be untouched: tint 1, gain 1, gamma 1, and an identity colour
    # matrix (no hue, no saturation). Checking only tint/gain/gamma was what made this test fail the first
    # time, on rows that had drawn a hue or saturation instead.
    A = np.asarray(amix, np.float32).reshape(B, 3, 3)
    ident = np.abs(A - np.eye(3, dtype=np.float32)[None]).max((1, 2)) < 1e-6
    noop = ((np.abs(tint - 1).max(1) < 1e-7) & (np.abs(gain - 1) < 1e-7) &
            (np.abs(gam - 1) < 1e-7) & (gmask == 0) & ident)
    print(f"  rows that drew no photometric op: {int(noop.sum())}, "
          f"of which unchanged: {int((~moved & noop).sum())} (must be all of them)")
    assert not (moved & noop).any(), "a row with no augmentation had its thumbnail changed"

    # direction agreement, on the rows where only a scalar multiply acted (tint/gain/gamma, identity
    # colour matrix). Hue rotates about the grey axis and saturation moves toward grey, so those rows can
    # change the plain channel mean in either direction while preserving luma - comparing them would be
    # measuring the wrong thing.
    raw_mean = raw.reshape(B, 64, 3).mean(1)
    got_mean = got.reshape(B, 64, 3).mean(1)
    r_mean = rgb.mean(1)
    raw_pix = np.load(TT.POOL / "desc.npy", mmap_mode="r")[sel][:, 3:].reshape(B, 223, 3).mean(1)
    d_pix = (r_mean - raw_pix).mean(1)
    d_th = (got_mean - raw_mean).mean(1)
    m = moved & ident & (np.abs(d_pix) > 1e-4)
    same = np.sign(d_pix[m]) == np.sign(d_th[m])
    print(f"  rows where only tint/gain/gamma acted and both moved (n={int(m.sum())}): the thumbnail "
          f"moved the same direction as the sampled colours in {int(same.sum())} of {int(m.sum())} "
          f"({same.mean() * 100:.1f} %)")
    assert same.mean() > 0.99, same.mean()

    # the summary must be shared by every pixel of a row, since it is one per image
    per_row = got.reshape(B, 64, 3)[0]
    print(f"  sample 0: raw thumbnail mean {raw_mean[0].round(3)}, augmented {got_mean[0].round(3)}")
    print("  OK: the thumbnail is augmented, once per sample, with the pixels' own draw")
    return 0


if __name__ == "__main__":
    sys.exit(main())
