"""Seen vs unseen: the same measurements on training-set analogues of the cauldron."""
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

GROUPS = {
    "UNSEEN (holdout)": ["AA3_cauldron", "AHM_metal_trash_can", "AA_ring2"],
    "SEEN (train)": ["AHM_horse_head", "AHM_trowel_01", "AAW_gauntlet"],
}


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
    for gname, texs in GROUPS.items():
        print("#" * 100)
        print(gname)
        for tex in texs:
            e = sets[tex]
            alb, rough, ao, metal = DT.load_arrays(e)
            img = torch.from_numpy(alb.astype(np.float32) / 255.0).permute(2, 0, 1)
            gt = np.stack([rough, ao, metal], -1).astype(np.float32) / 255.0
            mm = gt[..., 2] > 0.5
            print("-" * 100)
            print(
                f"{tex}  GT metal mean {gt[...,2].mean():.3f}   metal region {mm.mean()*100:.1f}% "
                f"(GT there {gt[...,2][mm].mean():.3f}, elsewhere {gt[...,2][~mm].mean():.3f})"
            )
            print(f"  {'model':12s}{'metalMAE':>10s}{'const':>8s}{'pred_mu':>9s}{'metalMAE_onobject':>19s}{'pred_onobject':>15s}{'r_hp':>8s}")
            for name, m in models.items():
                y = INF.full_map(m, img, mode="circular").permute(1, 2, 0).numpy()
                p, g = y[..., 2], gt[..., 2]
                print(
                    f"  {name:12s}{np.abs(p-g).mean():10.3f}{np.abs(g.mean()-g).mean():8.3f}{p.mean():9.3f}"
                    f"{np.abs(p[mm]-g[mm]).mean():19.3f}{p[mm].mean():15.3f}{corr(hp(p), hp(g)):8.3f}"
                )


if __name__ == "__main__":
    main()
