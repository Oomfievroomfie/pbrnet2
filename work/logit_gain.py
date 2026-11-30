"""Per-channel logit gain: a 3x1 connection before the sigmoid, not a 3x3 mixing after it.

A sigmoid can only emit exact 0 or 1 by saturating, and in float32 that needs a pre-activation of
about 17 (or -104 for underflow to 0). Forcing the shared trunk to produce those magnitudes means the
pre-activations of every channel and every pixel live in a useless range, and it is exactly the
opposite of what the targets want: 86.4 % of metalness targets are exactly 0 and 41.6 % of AO targets
are exactly 1.

One gain and one bias per channel - six parameters, no cross-channel mixing - lets each channel place
its own steep region and reach both bounds with finite logits, while keeping the output a valid
sigmoid in (0, 1). This is also what the reference model got wrong in the other direction: its 3x3
map sat *after* the sigmoid, so it could only break the bounds that the sigmoid had just enforced.
"""
from pathlib import Path

W = Path(__file__).parent
p = W / "pbrnet" / "models.py"
s = p.read_text()

old = '''    use_hint = True
    affine_head = True

    def __init__(self, hidden=(192, 128, 64, 16)):
        super().__init__()
        dims = [self.in_dim, *hidden]
        layers = []
        for a, b in zip(dims[:-1], dims[1:]):
            layers += [nn.Linear(a, b), nn.LeakyReLU(0.1)]
        self.trunk = nn.Sequential(*layers)
        self.out = nn.Linear(hidden[-1], 3)
        if self.affine_head:
            self.affine = nn.Linear(3, 3)
            nn.init.eye_(self.affine.weight)
            nn.init.zeros_(self.affine.bias)
        else:
            self.affine = None'''
new = '''    use_hint = True
    affine_head = True
    out_gain = False

    def __init__(self, hidden=(192, 128, 64, 16)):
        super().__init__()
        dims = [self.in_dim, *hidden]
        layers = []
        for a, b in zip(dims[:-1], dims[1:]):
            layers += [nn.Linear(a, b), nn.LeakyReLU(0.1)]
        self.trunk = nn.Sequential(*layers)
        self.out = nn.Linear(hidden[-1], 3)
        if self.affine_head:
            self.affine = nn.Linear(3, 3)
            nn.init.eye_(self.affine.weight)
            nn.init.zeros_(self.affine.bias)
        else:
            self.affine = None
        if self.out_gain:
            # one gain and one bias per output channel, on the logits: 3x1, not 3x3
            self.logit_gain = nn.Parameter(torch.ones(3))
            self.logit_bias = nn.Parameter(torch.zeros(3))

    def head(self, pre):
        """Logit -> output. The per-channel gain decides how sharply each channel bends."""
        if getattr(self, "logit_gain", None) is not None:
            pre = pre * self.logit_gain + self.logit_bias
        return torch.sigmoid(pre)'''
assert s.count(old) == 1
s = s.replace(old, new)

old = '''        p = torch.sigmoid(self.out(self.trunk(x)))
        return self.affine(p) if self.affine is not None else p'''
new = '''        p = self.head(self.out(self.trunk(x)))
        return self.affine(p) if self.affine is not None else p'''
assert s.count(old) == 1
s = s.replace(old, new)

old = '''        z = torch.cat([desc, chroma, self._local(desc)], 1)
        return torch.sigmoid(self.out(self.trunk(z)))'''
new = '''        z = torch.cat([desc, chroma, self._local(desc)], 1)
        return self.head(self.out(self.trunk(z)))'''
assert s.count(old) == 1
s = s.replace(old, new)

old = '''        z = torch.cat([desc, chroma, self._local(desc), x[:, self.pre_end :]], 1)
        base = torch.sigmoid(self.out(self.trunk(z)))'''
new = '''        z = torch.cat([desc, chroma, self._local(desc), x[:, self.pre_end :]], 1)
        base = self.head(self.out(self.trunk(z)))'''
assert s.count(old) == 1
s = s.replace(old, new)

# variants
old = "class DescrNetColour(DescrNet):"
new = '''class DescrNetGain(DescrNet):
    """descrnet plus the per-channel logit gain (3x1 before the sigmoid)."""

    out_gain = True


class DescrConvGateGain(DescrConvGateNet):
    """The recommended design plus the per-channel logit gain."""

    out_gain = True


class DescrNetColour(DescrNet):'''
assert s.count(old) == 1
s = s.replace(old, new)

old = '''    "descrnet": DescrNet,'''
new = '''    "descrnet": DescrNet,
    "descrnet_gain": DescrNetGain,'''
assert s.count(old) == 1
s = s.replace(old, new)

old = '''    "descrconvgate": DescrConvGateNet,'''
new = '''    "descrconvgate": DescrConvGateNet,
    "descrconvgate_gain": DescrConvGateGain,'''
assert s.count(old) == 1
s = s.replace(old, new)
p.write_text(s)
print("per-channel logit gain added (3x1 before the sigmoid)")
