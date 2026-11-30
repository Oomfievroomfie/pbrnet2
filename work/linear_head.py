"""A linear output head with the clamp at inference only: exact 0/1, full gradient at the bounds."""
from pathlib import Path

W = Path(__file__).parent
p = W / "pbrnet" / "models.py"
s = p.read_text()

old = '''    def head(self, pre):
        """Logit -> output. The per-channel gain decides how sharply each channel bends."""
        if getattr(self, "logit_gain", None) is not None:
            pre = pre * self.logit_gain + self.logit_bias
        return torch.sigmoid(pre)'''
new = '''    out_act = "sigmoid"

    def head(self, pre):
        """Logit -> output.

        `sigmoid` is the reference's head; `linear` predicts the value directly, which can emit
        exactly 0 or exactly 1 and keeps the MSE gradient of magnitude 2(pred - target) at those
        targets instead of damping it by sigmoid'(logit). The [0, 1] range is enforced at inference
        by `predict`, not inside the loss.
        """
        if getattr(self, "logit_gain", None) is not None:
            pre = pre * self.logit_gain + self.logit_bias
        return torch.sigmoid(pre) if self.out_act == "sigmoid" else pre'''
assert s.count(old) == 1
s = s.replace(old, new)

old = "class DescrGlobalNet(DescriptorMLP):"
new = '''class DescrConvGateLin(DescrConvGateNet):
    """The recommended design with a linear output head (clamped to [0, 1] at inference)."""

    out_act = "linear"


class DescrNetLin(DescrNet):
    """descrnet with a linear output head, for the same comparison one level down."""

    out_act = "linear"


class DescrGlobalNet(DescriptorMLP):'''
assert s.count(old) == 1
s = s.replace(old, new, 1)

old = '''    "descrconvgate": DescrConvGateNet,'''
new = '''    "descrconvgate": DescrConvGateNet,
    "descrconvgate_lin": DescrConvGateLin,'''
assert s.count(old) == 1
s = s.replace(old, new)

old = '''    "descrnet_gain": DescrNetGain,'''
new = '''    "descrnet_gain": DescrNetGain,
    "descrnet_lin": DescrNetLin,'''
assert s.count(old) == 1
s = s.replace(old, new)
p.write_text(s)
print("linear head added")
