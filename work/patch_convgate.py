"""Combined model: learned local operator over the 9x9 grid + image-level metalness gate."""
from pathlib import Path

p = Path(__file__).parent / "pbrnet" / "models.py"
s = p.read_text()

anchor = "class DescrGlobalNet(DescriptorMLP):"
new = '''class DescrConvGateNet(DescrConvNet):
    """Learned local operator over the 9x9 sampled grid, plus the image-level metalness gate.

    Input layout: descriptor + chroma (699), per-material octave statistics (54).  The trunk and the
    local operator read the first 699; the gate reads the last 54.
    """

    needs_stats = True
    gate_dim = 54

    def __init__(self, hidden=(192, 128, 64, 64), hid=12):
        super().__init__(hidden, hid)
        self.g1 = nn.Linear(self.gate_dim, 32)
        self.g2 = nn.Linear(32, 1)
        nn.init.zeros_(self.g2.weight)
        nn.init.constant_(self.g2.bias, 2.0)

    def forward(self, x, thumb=None):
        base = super().forward(x[:, :699], thumb)
        if x.shape[1] <= 699:
            return base
        s = torch.sigmoid(self.g2(torch.relu(self.g1(x[:, 699:]))))
        return torch.cat([base[:, :2], base[:, 2:3] * s], 1)


class DescrGlobalNet(DescriptorMLP):'''
assert anchor in s, "anchor"
s = s.replace(anchor, new, 1)
s = s.replace(
    '    "descrconv": DescrConvNet,',
    '    "descrconv": DescrConvNet,\n    "descrconvgate": DescrConvGateNet,',
)
p.write_text(s)
print("added DescrConvGateNet")
