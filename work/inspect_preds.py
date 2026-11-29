"""Signed statistics for the rendered textures: mean GT vs mean prediction per channel."""
import numpy as np
import torch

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


def main():
    torch.set_num_threads(6)
    models = {n: RUN.load_run(t)[0] for n, t in RUNS}
    sets = {s["set"]: s for s in DT.load_sets()}
    for tex in TEX:
        e = sets[tex]
        alb, rough, ao, metal = DT.load_arrays(e)
        img = torch.from_numpy(alb.astype(np.float32) / 255.0).permute(2, 0, 1)
        gt = np.stack([rough, ao, metal], -1).astype(np.float32) / 255.0
        print("=" * 108)
        print(f"{tex}   GT mean  rough={gt[...,0].mean():.3f}  AO={gt[...,1].mean():.3f}  metal={gt[...,2].mean():.3f}")
        print(f"{'model':12s}" + "".join(f"{'pred ' + c:>12s}{'bias ' + c:>12s}{'MAE ' + c:>11s}" for c in CH))
        for name, m in models.items():
            y = INF.full_map(m, img, mode="circular").permute(1, 2, 0).numpy()
            row = f"{name:12s}"
            for ci in range(3):
                p, g = y[..., ci], gt[..., ci]
                row += f"{p.mean():12.3f}{(p - g).mean():12.3f}{np.abs(p - g).mean():11.3f}"
            print(row)
        # breakdown on the metal / non-metal regions of the ground truth
        mm, mn = gt[..., 2] > 0.5, gt[..., 2] <= 0.5
        if mm.any():
            print(f"  GT metal pixels: {mm.mean()*100:.1f}%   on them GTmetal mean={gt[...,2][mm].mean():.3f}")
            for name, m in models.items():
                y = INF.full_map(m, img, mode="circular").permute(1, 2, 0).numpy()
                print(
                    f"    {name:12s} pred on metal px {y[...,2][mm].mean():.3f}   "
                    f"pred on non-metal px {y[...,2][mn].mean():.3f}   "
                    f"metal-region MAE {np.abs(y[...,2][mm]-gt[...,2][mm]).mean():.3f}"
                )


if __name__ == "__main__":
    main()
