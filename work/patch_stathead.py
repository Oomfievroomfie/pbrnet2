"""Statistics head: predict the per-material output distribution from a thumbnail, feed it in.

A 32x32 thumbnail -> (mean, std, MAD) of each of the three output maps = 9 numbers, appended to the
per-pixel input.  This is a learned prior over what the material's *output* looks like: a material
whose metalness std and MAD are predicted near zero cannot justify large metal regions.

The numbers are consumed detached (the head is trained by its own auxiliary loss against the true
per-material statistics), which keeps the plumbing simple and lets the head be measured separately.
Conditioning dropout substitutes the dataset-mean statistics for a random fraction of samples so the
trunk cannot rely on the head, which is the overfitting guard.
"""
from pathlib import Path

W = Path(__file__).parent

# ---- model ---------------------------------------------------------------------------
p = W / "pbrnet" / "models.py"
s = p.read_text()
anchor = "class DescrGlobalNet(DescriptorMLP):"
new = '''class DescrStatNet(DescrNetColour):
    """Descrcolour + 9 predicted per-material output statistics (mean, std, MAD per map).

    Input layout is [descriptor+chroma (699), predicted stats (9)].  `stat_dropout` replaces the
    predicted statistics with the dataset-mean prior for that fraction of samples, so the trunk
    cannot depend on them; that is the guard against memorising per-material statistics.
    """

    needs_colour = True
    stat_dim = 9
    trunk_dim = 699
    stat_dropout = 0.15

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

    def stats(self, thumb):
        """thumb: [B,3,32,32] -> [B,9] predicted (mean, std, MAD) per output map."""
        h = thumb
        for c, b in zip(self.sc, self.sb):
            h = F.relu(b(c(h)), inplace=True)
        return self.shead(h.flatten(1))

    def forward(self, x, thumb=None):
        base = super().forward(x[:, : self.trunk_dim], thumb)
        if x.shape[1] > self.trunk_dim:
            return base
        return base


class DescrGlobalNet(DescriptorMLP):'''
assert anchor in s
s = s.replace(anchor, new, 1)
s = s.replace('    "descrgate": DescrGateNet,', '    "descrgate": DescrGateNet,\n    "descrstat": DescrStatNet,')
p.write_text(s)
print("patched models.py")

# ---- batcher: append the detached predicted statistics + expose the aux target --------
p = W / "train.py"
s = p.read_text()
old = """    def __init__(self, train_sets, bs, seed=0, cfg=None, stats=False, colour=False):"""
new = """    def __init__(self, train_sets, bs, seed=0, cfg=None, stats=False, colour=False, stathead=None):"""
assert old in s
s = s.replace(old, new)
old = """        self.expo = cfg.get("expo", False)"""
new = """        self.expo = cfg.get("expo", False)
        self.stathead = stathead
        self.last_stat_pred = None
        self.last_stat_tgt = None
        if stathead is not None:
            o = np.load(ROOT / "data" / "out_stats.npy").astype(np.float32)
            self.out_stats = torch.from_numpy(o)
            self.stat_prior = torch.from_numpy(o.mean(0, keepdims=True).astype(np.float32))"""
assert old in s
s = s.replace(old, new)

old = """        ms = torch.from_numpy(self.msmooth[np.sort(sel)].astype(np.float32)) if self.msmooth is not None else None"""
new = """        ms = torch.from_numpy(self.msmooth[np.sort(sel)].astype(np.float32)) if self.msmooth is not None else None
        if self.stathead is not None:
            si = torch.from_numpy(self.setidx[sel].astype(np.int64))
            th = torch.from_numpy(np.stack([np.asarray(self.thumbs[int(k)]) for k in si])).float()
            th = F.adaptive_avg_pool2d(th.permute(0, 3, 1, 2), 32)
            with torch.no_grad():
                s9 = self.stathead(th)
            if self.training_dropout and float(torch.rand(1)) < self.training_dropout:
                s9 = self.stat_prior.expand_as(s9)
            self.last_stat_pred = s9
            self.last_stat_tgt = self.out_stats[si]
            d = torch.cat([d, s9], 1)"""
assert old in s
s = s.replace(old, new)

old = """        self.stathead = stathead
        self.last_stat_pred = None"""
new = """        self.stathead = stathead
        self.training_dropout = cfg.get("stat_dropout", 0.0)
        self.last_stat_pred = None"""
assert old in s
s = s.replace(old, new)

# thumbs table for the stats head
old = """        msp = POOL / "metal_smooth.npy\""""
new = """        if stathead is not None:
            self.thumbs = np.stack([t[0] for t in (DT.load_thumbs(e) for e in DT.load_sets())])
        msp = POOL / "metal_smooth.npy\""""
assert old in s
s = s.replace(old, new)

old = """            colour=getattr(model, "needs_colour", False),
        )"""
new = """            colour=getattr(model, "needs_colour", False),
            stathead=(model.stats if hasattr(model, "stats") else None),
        )"""
assert old in s
s = s.replace(old, new)
s = s.replace(
    """            stats=getattr(model, "needs_stats", False),
            colour=getattr(model, "needs_colour", False),
        ) if not args.expo else PoolBatcher(""",
    """            stats=getattr(model, "needs_stats", False),
            colour=getattr(model, "needs_colour", False),
            stathead=(model.stats if hasattr(model, "stats") else None),
        ) if not args.expo else PoolBatcher(""",
)

old = """        if args.gate_lambda and getattr(batcher, "last_gate", None) is not None:"""
new = """        if args.stat_lambda and getattr(batcher, "last_stat_pred", None) is not None:
            l = l + args.stat_lambda * F.mse_loss(batcher.last_stat_pred, batcher.last_stat_tgt)
        if args.gate_lambda and getattr(batcher, "last_gate", None) is not None:"""
assert old in s
s = s.replace(old, new)

old = """    p.add_argument("--gate_lambda", type=float, default=0.0, help="weight of the per-material gate loss")"""
new = """    p.add_argument("--gate_lambda", type=float, default=0.0, help="weight of the per-material gate loss")
    p.add_argument("--stat_lambda", type=float, default=0.0, help="weight of the output-statistics head loss")"""
assert old in s
s = s.replace(old, new)

# cfg for the head
s = s.replace(
    "dihedral=True, expo=args.expo, gate=getattr(model, \"gate_dim\", 0) > 0),",
    "dihedral=True, expo=args.expo, gate=getattr(model, \"gate_dim\", 0) > 0,\n                     stat_dropout=getattr(model, \"stat_dropout\", 0.0)),",
)
p.write_text(s)
print("patched train.py")
