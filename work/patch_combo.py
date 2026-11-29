from pathlib import Path

p = Path(__file__).resolve().parent.parent / "work" / "pbrnet" / "models.py"
s = p.read_text()
anchor = "class DescrGlobalNet(DescriptorMLP):"
new = '''class DescrGateStat(DescrNetColour):
    """Chroma features + statistics head + image-level metalness gate in one model.

    Input layout (matching the trainer and the evaluator): descriptor+chroma (699), per-material
    octave statistics for the gate (54), predicted output statistics (9) = 762.  The trunk reads
    the 699 and the 9; the gate reads the 54.
    """

    needs_colour = True
    needs_stats = True
    stat_dim = 9
    stat_dropout = 0.15
    gate_dim = 54
    chroma_end = 699
    pre_end = 753

    def __init__(self, hidden=(192, 128, 64, 64), hid=12):
        super().__init__(hidden)
        self.sc = nn.ModuleList([
            nn.Conv2d(3, hid, 3, stride=2, padding=1, bias=False),
            nn.Conv2d(hid, hid + 4, 3, stride=2, padding=1, bias=False),
            nn.Conv2d(hid + 4, 24, 3, stride=2, padding=1, bias=False),
        ])
        self.sb = nn.ModuleList([nn.BatchNorm2d(hid), nn.BatchNorm2d(hid + 4), nn.BatchNorm2d(24)])
        self.shead = nn.Linear(4 * 4 * 24, self.stat_dim)
        self.register_buffer("stat_prior", torch.zeros(1, self.stat_dim))
        first = self.trunk[0]
        self.trunk[0] = nn.Linear(self.in_dim + self.stat_dim, first.out_features)
        self.in_dim = self.in_dim + self.stat_dim
        self.g1 = nn.Linear(self.gate_dim, 32)
        self.g2 = nn.Linear(32, 1)
        nn.init.zeros_(self.g2.weight)
        nn.init.constant_(self.g2.bias, 2.0)

    def stats(self, thumb):
        h = thumb
        for c, b in zip(self.sc, self.sb):
            h = F.relu(b(c(h)), inplace=True)
        return self.shead(h.flatten(1))

    def gate(self, x):
        return torch.sigmoid(self.g2(torch.relu(self.g1(x[:, self.chroma_end : self.pre_end]))))

    def forward(self, x, thumb=None):
        pieces = torch.cat([x[:, : self.chroma_end], x[:, self.pre_end :]], 1)
        base = super().forward(pieces, thumb)
        s = self.gate(x) if x.shape[1] >= self.pre_end else torch.ones(base.shape[0], 1)
        return torch.cat([base[:, :2], base[:, 2:3] * s], 1)


class DescrGlobalNet(DescriptorMLP):'''
assert anchor in s
s = s.replace(anchor, new, 1)
s = s.replace('    "descrstat": DescrStatNet,', '    "descrstat": DescrStatNet,\n    "descrgas": DescrGateStat,')
p.write_text(s)
print("added DescrGateStat")
