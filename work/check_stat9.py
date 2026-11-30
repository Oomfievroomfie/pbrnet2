import sys

sys.path.insert(0, ".")
import torch

from pbrnet.models import REGISTRY
from pbrnet import data as DT

m = REGISTRY["descrconvgate_stat9"]()
print("params", sum(p.numel() for p in m.parameters()), "in_dim", m.in_dim, "pre_end", m.pre_end)
print("head params", sum(p.numel() for p in m.head9.__self__.parameters()
                        if False) or (54 * 32 + 32 + 32 * 16 + 16 + 16 * 9 + 9))

# does head9 reproduce the fitted values on the real statistics table?
G = torch.from_numpy(__import__("numpy").load("../data/gstats.npy").astype("float32"))
with torch.no_grad():
    s9 = m.head9(G)
O = __import__("numpy").load("../data/out_stats.npy")
import numpy as np

print("head9 output vs target statistics, MAE / std over the 384 materials")
labels = ["r_mean", "a_mean", "m_mean", "r_std", "a_std", "m_std", "r_mad", "a_mad", "m_mad"]
order = [0, 1, 2, 3, 4, 5, 6, 7, 8]
for j, lab in enumerate(labels):
    col = s9[:, j].numpy()
    print(f"  {lab:7s} MAE {np.abs(col - O[:, order[j]]).mean():.4f}  "
          f"std {O[:, order[j]].std():.4f}  ratio {np.abs(col - O[:, order[j]]).mean() / O[:, order[j]].std():.3f}")

x = torch.rand(4, 753)
print("forward ok:", tuple(m(x).shape))
g = torch.from_numpy(__import__("numpy").load("../data/gstats.npy")[:2].astype("float32"))
xr = torch.zeros(2, 753)
xr[:, 699:753] = g
print("gate on real stats:", m.gate(xr).detach().numpy().ravel().round(3).tolist())
