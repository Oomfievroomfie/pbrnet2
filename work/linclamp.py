"""Clamped linear head: the loss sees exactly what the metric sees, and 0/1 are reachable."""
from pathlib import Path

W = Path(__file__).parent
p = W / "pbrnet" / "models.py"
s = p.read_text()
old = '''        if getattr(self, "logit_gain", None) is not None:
            pre = pre * self.logit_gain + self.logit_bias
        return torch.sigmoid(pre) if self.out_act == "sigmoid" else pre'''
new = '''        if getattr(self, "logit_gain", None) is not None:
            pre = pre * self.logit_gain + self.logit_bias
        if self.out_act == "sigmoid":
            return torch.sigmoid(pre)
        if self.out_act == "linear_clamped":
            # the metric clamps to [0, 1], so the loss should too: an overshoot past 1 costs nothing
            # in the metric, and penalising it only teaches the model to hedge below 1
            return pre.clamp(0.0, 1.0)
        return pre'''
assert s.count(old) == 1
s = s.replace(old, new)

old = "class DescrNetLin(DescrNet):"
new = '''class DescrConvGateLinClamp(DescrConvGateNet):
    """The recommended design with a linear head clamped inside the loss as well as at inference."""

    out_act = "linear_clamped"


class DescrNetLin(DescrNet):'''
assert s.count(old) == 1
s = s.replace(old, new)

old = '''    "descrconvgate_lin": DescrConvGateLin,'''
new = '''    "descrconvgate_lin": DescrConvGateLin,
    "descrconvgate_linclamp": DescrConvGateLinClamp,'''
assert s.count(old) == 1
s = s.replace(old, new)
p.write_text(s)
print("clamped linear head added")
