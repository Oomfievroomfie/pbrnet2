"""Smoke test: conv+gate model with the frozen statistics head attached."""
import sys

import torch

sys.path.insert(0, ".")
from pbrnet.models import REGISTRY

ck = torch.load("../data/stathead.pt")
m = REGISTRY["descrconvgs"]()
print("params", sum(p.numel() for p in m.parameters()), "in_dim", m.in_dim, "pre_end", m.pre_end)
print("load:", m.stathead.load_state_dict(ck["state_dict"]))
for p in m.stathead.parameters():
    p.requires_grad_(False)
b = 2
x = torch.rand(b, 762)
th = torch.rand(b, 3, 32, 32)
y = m(x, th)
print("out", tuple(y.shape), "range", float(y.min()), float(y.max()))
y.sum().backward()
print("head grads:", [None if p.grad is None else float(p.grad.abs().sum())
                      for p in m.stathead.parameters()])
print("trunk[0] grad norm", float(m.trunk[0].weight.grad.norm()))
y2 = m(torch.rand(b, 699))
print("no-stats path", tuple(y2.shape))
