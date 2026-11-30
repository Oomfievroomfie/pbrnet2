import sys

sys.path.insert(0, ".")
import torch

from pbrnet.models import REGISTRY

m = REGISTRY["descrconvgate_prior"]()
print("params", sum(p.numel() for p in m.parameters()),
      "gate params", sum(p.numel() for p in m.g1.parameters()))
x = torch.rand(4, 753)
g = x[:, 699:]
print("prior", m.prior(g).detach().numpy().round(4).tolist())
print("gate ", m.gate(x).detach().numpy().round(4).ravel().tolist())
print("out  ", tuple(m(x).shape))
# and on a real batch-shaped input from the descriptor path
from pbrnet import data as DT, evaluate as EV

pts = EV.points_for("hold", DT.make_splits())[:1]
desc = EV._descriptors(pts, "circular", True, True, False)
d = torch.from_numpy(desc[:4].astype("float32"))
print("real prior", m.prior(d[:, 699:]).detach().numpy().round(4).tolist())
