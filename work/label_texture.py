"""Does fine-scale texture energy predict the absence of metal?

Metal is smooth (it mirrors a smooth environment); the false positives are fibrous/granular. If the
labels support that, then the descriptor's finest octave carries the cue and any augmentation that
blurs it is destroying the discriminative signal.
"""
import numpy as np
import torch
import torch.nn.functional as F

from pbrnet import data as DT


def main():
    sets = DT.load_sets()
    rows = []
    for e in sets:
        alb, _, _, metal = DT.load_arrays(e)
        a = torch.from_numpy(alb.astype(np.float32) / 255.0).permute(2, 0, 1)[None]
        lum = a.mean(1, keepdim=True)
        # fine-scale energy: high-pass at 1 and 2 px
        hp1 = lum - F.avg_pool2d(F.pad(lum, (1, 1, 1, 1), mode="replicate"), 3, 1)
        hp2 = lum - F.avg_pool2d(F.pad(lum, (2, 2, 2, 2), mode="replicate"), 5, 1)
        m = metal.astype(np.float32) / 255.0
        rows.append(dict(set=e["set"], e1=float(hp1.abs().mean()), e2=float(hp2.abs().mean()),
                         metal=float(m.mean())))
    has = np.array([1.0 if r["metal"] > 0.01 else 0.0 for r in rows])
    e1 = np.array([r["e1"] for r in rows]); e2 = np.array([r["e2"] for r in rows])
    print(f"materials: {len(rows)}  with metal {int(has.sum())}")
    print(f"  corr(has metal, fine energy 1px) {np.corrcoef(has, e1)[0,1]:+.3f}"
          f"   corr(has metal, fine energy 2px) {np.corrcoef(has, e2)[0,1]:+.3f}")
    print(f"  metal materials  : fine energy mean {e1[has > 0].mean():.4f}")
    print(f"  non-metal        : fine energy mean {e1[has == 0].mean():.4f}")
    worst = ["AF_fur", "Snow012#1K", "AHM_kite_shield_body", "Bricks047#1K"]
    best = ["AM_BP5", "AHM_Lantern_01_brass", "MetalPlates013#1K", "AA3_cauldron"]
    by = {r["set"]: r for r in rows}
    print("  false-metal offenders:")
    for s in worst:
        print(f"    {s:26s} fine energy {by[s]['e1']:.4f}  metal {by[s]['metal']:.3f}")
    print("  real metal materials:")
    for s in best:
        print(f"    {s:26s} fine energy {by[s]['e1']:.4f}  metal {by[s]['metal']:.3f}")


if __name__ == "__main__":
    main()
