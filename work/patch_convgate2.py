from pathlib import Path

p = Path(__file__).parent / "pbrnet" / "models.py"
s = p.read_text()
old = """    def forward(self, x, thumb=None):
        base = super().forward(x[:, :699], thumb)
        if x.shape[1] <= 699:
            return base
        s = torch.sigmoid(self.g2(torch.relu(self.g1(x[:, 699:]))))
        return torch.cat([base[:, :2], base[:, 2:3] * s], 1)"""
new = """    def gate(self, x):
        return torch.sigmoid(self.g2(torch.relu(self.g1(x[:, 699:]))))

    def forward(self, x, thumb=None):
        base = super().forward(x[:, :699], thumb)
        if x.shape[1] <= 699:
            return base
        return torch.cat([base[:, :2], base[:, 2:3] * self.gate(x)], 1)"""
assert old in s
s = s.replace(old, new, 1)
p.write_text(s)
print("added gate() to DescrConvGateNet")
