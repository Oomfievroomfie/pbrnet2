"""Image-level metalness gate: p_metal = q_metal * s(material), s from whole-texture octave stats.

304 of 384 materials have no metalness anywhere, and the model puts 17-25 % of the image into a
false metal region on the worst of them (painted wood, paving stones, fur, leaves). "Does this
material contain metal at all" is a per-material question that a per-pixel model cannot represent;
a scalar gate can, and it suppresses the whole false field by construction while leaving the
per-pixel field q untouched on materials that do contain metal.

Supervised by a per-material label derived from the ground-truth metalness map ("contains metal"),
which is supervision, not an input: no target-derived value is fed in at inference.
"""
from pathlib import Path

W = Path(__file__).parent

# ---- model ---------------------------------------------------------------------------
p = W / "pbrnet" / "models.py"
s = p.read_text()
anchor = "class DescrGlobalNet(DescriptorMLP):"
new = '''class DescrGateNet(DescrNetColour):
    """Descrcolour with the metalness channel gated by a per-material scalar.

    Input layout is [descriptor+chroma (699), per-material octave stats (54)]; the trunk sees the
    first 699, the gate sees the last 54.  The gate starts near 0.9 so the metalness field is
    essentially unchanged at initialisation.
    """

    needs_colour = True
    needs_stats = True
    gate_dim = 54
    trunk_dim = 699

    def __init__(self, hidden=(192, 128, 64, 64)):
        super().__init__(hidden)
        self.g1 = nn.Linear(self.gate_dim, 32)
        self.g2 = nn.Linear(32, 1)
        nn.init.zeros_(self.g2.weight)
        nn.init.constant_(self.g2.bias, 2.0)

    def gate(self, x):
        return torch.sigmoid(self.g2(torch.relu(self.g1(x[:, self.trunk_dim :]))))

    def forward(self, x, thumb=None):
        base = super().forward(x[:, : self.trunk_dim], thumb)
        s = self.gate(x) if x.shape[1] > self.trunk_dim else torch.ones(base.shape[0], 1)
        return torch.cat([base[:, :2], base[:, 2:3] * s], 1)


class DescrGlobalNet(DescriptorMLP):'''
assert anchor in s
s = s.replace(anchor, new, 1)
s = s.replace('    "descrcolour": DescrNetColour,', '    "descrcolour": DescrNetColour,\n    "descrgate": DescrGateNet,')
p.write_text(s)
print("patched models.py")

# ---- batcher: expose the per-material "contains metal" label --------------------------
p = W / "train.py"
s = p.read_text()
old = """        msp = POOL / "metal_smooth.npy"
        self.msmooth = np.load(msp) if msp.exists() else None"""
new = """        msp = POOL / "metal_smooth.npy"
        self.msmooth = np.load(msp) if msp.exists() else None
        # per-material "contains metal" label, derived from the pool's own targets
        self.last_gate = None
        if cfg.get("gate"):
            tgt_all = np.load(POOL / "tgt.npy", mmap_mode="r")
            nset = int(self.setidx.max()) + 1
            sums = np.zeros(nset)
            counts = np.zeros(nset)
            for s0 in range(0, len(self.setidx), 65536):
                si = self.setidx[s0 : s0 + 65536]
                np.add.at(sums, si, np.asarray(tgt_all[s0 : s0 + 65536, 2], dtype=np.float64))
                np.add.at(counts, si, 1.0)
            self.has_metal = (sums / np.maximum(counts, 1) > 0.01).astype(np.float32)"""
assert old in s
s = s.replace(old, new)

old = """        ms = torch.from_numpy(self.msmooth[np.sort(sel)].astype(np.float32)) if self.msmooth is not None else None
        return d, torch.from_numpy(t), ms"""
new = """        ms = torch.from_numpy(self.msmooth[np.sort(sel)].astype(np.float32)) if self.msmooth is not None else None
        if getattr(self, "has_metal", None) is not None:
            self.last_gate = torch.from_numpy(self.has_metal[self.setidx[sel]]).view(-1, 1)
        return d, torch.from_numpy(t), ms"""
assert old in s
s = s.replace(old, new)

old = """            cfg=dict(blur_p=0.5, tint_p=0.5, hint_p=0.5 if model.use_hint else 1.0,
                     dihedral=True, expo=True),"""
new = """            cfg=dict(blur_p=0.5, tint_p=0.5, hint_p=0.5 if model.use_hint else 1.0,
                     dihedral=True, expo=args.expo, gate=getattr(model, "gate_dim", 0) > 0),"""
assert old in s
s = s.replace(old, new)
s = s.replace(
    """            cfg=dict(blur_p=0.5, tint_p=0.5, hint_p=0.5 if model.use_hint else 1.0,
                     dihedral=True, expo=True),""",
    """            cfg=dict(blur_p=0.5, tint_p=0.5, hint_p=0.5 if model.use_hint else 1.0,
                     dihedral=True, expo=args.expo, gate=getattr(model, "gate_dim", 0) > 0),""",
)
s = s.replace(
    """            cfg=dict(blur_p=0.5, tint_p=0.5, hint_p=0.5 if model.use_hint else 1.0, dihedral=True),""",
    """            cfg=dict(blur_p=0.5, tint_p=0.5, hint_p=0.5 if model.use_hint else 1.0,
                     dihedral=True, expo=args.expo, gate=getattr(model, "gate_dim", 0) > 0),""",
)

old = """        if args.smooth_metal and ms is not None:"""
new = """        if args.gate_lambda and getattr(batcher, "last_gate", None) is not None:
            l = l + args.gate_lambda * F.mse_loss(model.gate(x), batcher.last_gate)
        if args.smooth_metal and ms is not None:"""
assert old in s
s = s.replace(old, new)

old = """    p.add_argument("--expo", action="store_true", help="global gain/gamma jitter (illumination)")"""
new = """    p.add_argument("--expo", action="store_true", help="global gain/gamma jitter (illumination)")
    p.add_argument("--gate_lambda", type=float, default=0.0, help="weight of the per-material gate loss")"""
assert old in s
s = s.replace(old, new)
p.write_text(s)
print("patched train.py")
