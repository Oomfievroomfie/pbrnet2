"""Does the coarse lattice add boundary/equivariance error beyond what the descriptor already has?"""
import sys

import numpy as np
import torch

sys.path.insert(0, ".")
from pbrnet import data as DT
from pbrnet import infer as INF
from pbrnet import runs as RUN

torch.set_num_threads(6)
model, _ = RUN.load_run("r18_convgate_noblur")
model.eval()
torch.manual_seed(0)
img = torch.rand(3, 512, 512)

print("roll equivariance (circular): mean |roll(pred) - pred(roll(img))|")
print(f"{'roll':>6s}{'exact':>10s}{'coarse s2':>11s}")
yp = INF.full_map(model, img, "circular")
yc = INF.coarse_map(model, img, "circular", stride=2)
for roll in (512, 256, 128, 64, 16, 4, 2):
    e = float((torch.roll(yp, roll, dims=1) - INF.full_map(model, torch.roll(img, roll, dims=2), "circular")).abs().mean())
    c = float((torch.roll(yc, roll, dims=1) - INF.coarse_map(model, torch.roll(img, roll, dims=2), "circular", 2)).abs().mean())
    print(f"{roll:6d}{e:10.5f}{c:11.5f}")

# tiling seam on a genuinely tileable texture, against the ground truth's own seam level
print("\ntiling seam ratio (wrap mode, tileable sources), 1.0 = as smooth as the interior")
sets = {e["set"]: e for e in DT.load_sets()}
for tex in ("PavingStones114#1K", "MetalPlates011#1K", "Bricks075B#1K", "Fabric025#1K"):
    e = sets[tex]
    alb, rough, ao, metal = DT.load_arrays(e)
    im = torch.from_numpy(alb.astype(np.float32) / 255.0).permute(2, 0, 1)
    gt = np.stack([rough, ao, metal], -1).astype(np.float32) / 255.0
    gt = gt.transpose(2, 0, 1)
    row = f"{tex:20s}"
    for name, y in (("exact", INF.full_map(model, im, "circular")),
                    ("coarse2", INF.coarse_map(model, im, "circular", 2)),
                    ("coarse4", INF.coarse_map(model, im, "circular", 4))):
        a = y.numpy()
        # a seam at the wrap join: column 0 should continue from column -1
        j = np.abs(np.diff(np.concatenate([a[:, :, -1:], a[:, :, :1]], 2), axis=2)).mean()
        i = np.abs(np.diff(a, axis=2)).mean()
        g = np.abs(np.diff(np.concatenate([gt[:, :, -1:], gt[:, :, :1]], 2), axis=2)).mean()
        gi = np.abs(np.diff(gt, axis=2)).mean()
        row += f"  {name} {j / i:.2f} (gt {g / gi:.2f})"
    print(row)
