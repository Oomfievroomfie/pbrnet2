"""Scaled sigmoid head: 1.2 * sigmoid(x) - 0.1.

Range (-0.1, 1.1), so exactly 0.0 needs sigmoid(x) = 1/12 and exactly 1.0 needs 11/12: |x| about
2.49, against about 17 for a plain sigmoid. At x = 2.49 the gradient is 1.2 * sigmoid'(2.49) = 0.077,
so the bounds are reachable AND still carry gradient, unlike both the plain sigmoid (4e-8 at the
point where it finally rounds to 1) and a clamped linear head (zero gradient once outside [0, 1]).
"""
from pathlib import Path

W = Path(__file__).parent
p = W / "pbrnet" / "models.py"
s = p.read_text()
old = '''        if self.out_act == "linear_clamped":'''
new = '''        if self.out_act == "scaled":
            return 1.2 * torch.sigmoid(pre) - 0.1
        if self.out_act == "linear_clamped":'''
assert s.count(old) == 1
s = s.replace(old, new)

old = "class DescrConvGateLinClamp(DescrConvGateNet):"
new = '''class DescrConvGateScaled(DescrConvGateNet):
    """The recommended design with 1.2 * sigmoid(logit) - 0.1 as the output head."""

    out_act = "scaled"


class DescrNetScaled(DescrNet):
    """descrnet with the scaled sigmoid head, for the same comparison one level down."""

    out_act = "scaled"


class DescrConvGateLinClamp(DescrConvGateNet):'''
assert s.count(old) == 1
s = s.replace(old, new)

old = '''    "descrconvgate_linclamp": DescrConvGateLinClamp,'''
new = '''    "descrconvgate_linclamp": DescrConvGateLinClamp,
    "descrconvgate_scaled": DescrConvGateScaled,
    "descrnet_scaled": DescrNetScaled,'''
assert s.count(old) == 1
s = s.replace(old, new)
p.write_text(s)
print("scaled sigmoid head added")
