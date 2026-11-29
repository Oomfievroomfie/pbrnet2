"""A learned local operator over the sampled 9x9 grid, before the MLP.

The descriptor model's structural gap versus the convolutional candidates is that it has no
weight-shared local operator: every one of the 243 finest-octave numbers gets its own first-layer
weight, so "micro-textured" has to be re-learned at every position and every material. This adds a
3x3 conv stack over the 9x9 sampled grid at the finest octave (sharing weights across the 9x9
positions) and feeds back:

  centre response of layer 1        (hid)
  centre response of layer 2        (hid)
  mean |layer1 - centre|            (hid)  <- a *learned* texture-energy statistic
  spatial mean of layer 1           (hid)

That gives the model a learned micro-texture detector, which the label statistics say is the cue
that separates metal from non-metal (corr -0.204) and which the raw descriptor does not expose
linearly.
"""
from pathlib import Path

p = Path(__file__).parent / "pbrnet" / "models.py"
s = p.read_text()
anchor = "class DescrGlobalNet(DescriptorMLP):"
new = '''class DescrConvNet(DescrNet):
    """Descrcolour plus a learned 3x3 conv stack over the finest 9x9 sampled grid."""

    needs_colour = True
    hid = 12
    n_feat = 4 * hid
    in_dim = 672 + 27 + n_feat

    def __init__(self, hidden=(192, 128, 64, 64), hid=12):
        super().__init__(hidden)
        self.hid = hid
        self.c1 = nn.Conv2d(3, hid, 3, padding=0, bias=False)
        self.b1 = nn.BatchNorm2d(hid)
        self.c2 = nn.Conv2d(hid, hid, 3, padding=0, bias=False)
        self.b2 = nn.BatchNorm2d(hid)

    def _local(self, desc):
        g = desc[:, 3 : 3 + 243].reshape(-1, 81, 3).permute(0, 2, 1).reshape(-1, 3, 9, 9)
        h1 = F.relu(self.b1(self.c1(g)), inplace=True)          # 9x9 -> 7x7
        h2 = F.relu(self.b2(self.c2(h1)), inplace=True)         # 7x7 -> 5x5
        c1 = h1[:, :, 3, 3]
        c2 = h2[:, :, 2, 2]
        tex = (h1 - c1[:, :, None, None]).abs().mean((2, 3))
        gavg = h1.mean((2, 3))
        return torch.cat([c1, c2, tex, gavg], 1)

    def forward(self, x, thumb=None):
        if not hasattr(self, "c1"):
            return super().forward(x, thumb)
        desc, chroma = x[:, :672], x[:, 672:699]
        z = torch.cat([desc, chroma, self._local(desc)], 1)
        return torch.sigmoid(self.out(self.trunk(z)))


class DescrGlobalNet(DescriptorMLP):'''
assert anchor in s, "models anchor"
s = s.replace(anchor, new, 1)
s = s.replace('    "descrtex": DescrTexGateNet,', '    "descrtex": DescrTexGateNet,\n    "descrconv": DescrConvNet,')
p.write_text(s)
print("added DescrConvNet")
