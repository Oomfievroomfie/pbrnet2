"""Measured qualitative metrics: does a model's spatial variation track the ground truth?

For every texture x model x channel:
  mean/bias/MAE, the MAE of the best constant predictor (predict the GT mean),
  the within-image Pearson correlation of prediction with GT, and the same correlation
  after removing a 17x17 box-blurred low-pass (so it measures *local structure*, not level).
"""
import numpy as np
import torch
import torch.nn.functional as F

from pbrnet import data as DT
from pbrnet import infer as INF
from pbrnet import runs as RUN

RUNS = [
    ("baseline", "r4_baseline"),
    ("descrnet", "r4_descrnet"),
    ("descrglobal", "r6_descrglobal"),
    ("msunet", "r5_msunet_sm"),
    ("pyrconv", "r5_pyrconv_sm"),
    ("dilated", "r4_dilated"),
]
TEX = ["AA3_cauldron", "AHM_metal_trash_can", "AA_ring2", "AHT_rough_wood", "AZ_wood floor 1", "AHT_rocky_terrain"]
CH = ["rough", "AO", "metal"]


def hp(a, k=17):
    t = torch.from_numpy(a)[None, None].float()
    return (t - F.avg_pool2d(F.pad(t, (k // 2,) * 4, mode="reflect"), k, 1))[0, 0].numpy()


def corr(a, b):
    a = a.ravel() - a.mean()
    b = b.ravel() - b.mean()
    d = np.sqrt((a * a).sum() * (b * b).sum())
    return float((a * b).sum() / d) if d > 0 else 0.0


def main():
    torch.set_num_threads(6)
    models = {n: RUN.load_run(t)[0] for n, t in RUNS}
    sets = {s["set"]: s for s in DT.load_sets()}
    for tex in TEX:
        e = sets[tex]
        alb, rough, ao, metal = DT.load_arrays(e)
        img = torch.from_numpy(alb.astype(np.float32) / 255.0).permute(2, 0, 1)
        gt = np.stack([rough, ao, metal], -1).astype(np.float32) / 255.0
        print("=" * 116)
        print(f"{tex}   GT mean: rough {gt[...,0].mean():.3f}  AO {gt[...,1].mean():.3f}  metal {gt[...,2].mean():.3f}")
        print(
            f"{'model':12s}"
            + "".join(f"{'MAE ' + c:>10s}{'const':>8s}{'predmu':>8s}{'predsd':>8s}{'gtsd':>7s}{'r':>7s}{'r_hp':>7s}" for c in CH)
        )
        for name, m in models.items():
            y = INF.full_map(m, img, mode="circular").permute(1, 2, 0).numpy()
            row = f"{name:12s}"
            for ci in range(3):
                p, g = y[..., ci], gt[..., ci]
                mae = np.abs(p - g).mean()
                cm = np.abs(g.mean() - g).mean()  # MAE of the best constant
                row += f"{mae:10.3f}{cm:8.3f}{p.mean():8.3f}{p.std():8.3f}{g.std():7.3f}{corr(p, g):7.3f}{corr(hp(p), hp(g)):7.3f}"
            print(row)
        # metalness split by the ground-truth mask
        mm = gt[..., 2] > 0.5
        if mm.any() and (~mm).any():
            print(
                f"  GT metal region {mm.mean()*100:4.1f}% of frame, GT metal there {gt[...,2][mm].mean():.3f}; "
                f"background GT metal {gt[...,2][~mm].mean():.3f}"
            )
            for name, m in models.items():
                y = INF.full_map(m, img, mode="circular").permute(1, 2, 0).numpy()[..., 2]
                print(
                    f"    {name:12s} pred on metal px {y[mm].mean():.3f}  pred on background {y[~mm].mean():.3f}"
                    f"   metal-region MAE {np.abs(y[mm]-gt[...,2][mm]).mean():.3f}"
                    f"   background MAE {np.abs(y[~mm]-gt[...,2][~mm]).mean():.3f}"
                )


if __name__ == "__main__":
    main()
