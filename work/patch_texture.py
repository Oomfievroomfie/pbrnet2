from pathlib import Path

W = Path(__file__).parent

# ---- descriptor helper (insert before permutations) ----------------------------------
p = W / "pbrnet" / "descriptor.py"
s = p.read_text()
anchor = "def permutations():"
new = '''N_TEXTURE = 27  # per-octave MAD per channel, scaled


def texture_feats(desc, scale=20.0):
    """(N, 672) descriptor -> (N, 27) per-octave mean absolute deviation, per channel.

    The label statistics say this is the cue that separates metal from non-metal: correlation with
    "has metal" is -0.204, metal materials average 0.0141 fine energy against 0.0217, and every
    false-metal offender sits above every real metal material.  The descriptor contains the samples,
    but a deviation is not a linear function of them, so the first layer has to discover it and in
    24 k steps evidently does not.
    """
    rgb = desc[:, 3:].reshape(desc.shape[0], 223, 3)
    out = []
    for base, n in zip(BASES, GRIDS):
        v = rgb[:, base : base + n * n, :]
        out.append((v - v.mean(1, keepdim=True)).abs().mean(1))
    return torch.cat(out, 1) * scale


def permutations():'''
assert anchor in s, "descriptor anchor"
s = s.replace(anchor, new, 1)
p.write_text(s)
print("added texture_feats")

# ---- model ---------------------------------------------------------------------------
p = W / "pbrnet" / "models.py"
s = p.read_text()
anchor = "class DescrGlobalNet(DescriptorMLP):"
new = '''class DescrTexGateNet(DescrGateNet):
    """Descrgate plus 27 explicit per-octave fine-texture (MAD) features.

    Input layout: descriptor+chroma (699), texture MADs (27), per-material stats (54) = 780.
    The trunk reads the first 726, the gate the last 54.
    """

    needs_colour = True
    needs_stats = True
    needs_texture = True
    gate_dim = 54
    trunk_dim = 726

    def __init__(self, hidden=(192, 128, 64, 64)):
        super().__init__(hidden)
        first = self.trunk[0]
        self.trunk[0] = nn.Linear(self.trunk_dim, first.out_features)
        self.in_dim = self.trunk_dim

    def forward(self, x, thumb=None):
        base = DescrNetColour.forward(self, x[:, : self.trunk_dim], thumb)
        if x.shape[1] <= self.trunk_dim:
            return base
        s = torch.sigmoid(self.g2(torch.relu(self.g1(x[:, self.trunk_dim :]))))
        return torch.cat([base[:, :2], base[:, 2:3] * s], 1)


class DescrGlobalNet(DescriptorMLP):'''
assert anchor in s, "models anchor"
s = s.replace(anchor, new, 1)
s = s.replace('    "descrgas": DescrGateStat,', '    "descrgas": DescrGateStat,\n    "descrtex": DescrTexGateNet,')
p.write_text(s)
print("added DescrTexGateNet")

# ---- batcher -------------------------------------------------------------------------
p = W / "train.py"
s = p.read_text()
old = """        if self.stathead is not None:"""
new = """        if self.texture:
            d = torch.cat([d, D.texture_feats(d[:, :672])], 1)
        if self.stathead is not None:"""
assert old in s, "batcher append"
s = s.replace(old, new, 1)
old = "    def __init__(self, train_sets, bs, seed=0, cfg=None, stats=False, colour=False, stathead=None):"
new = ("    def __init__(self, train_sets, bs, seed=0, cfg=None, stats=False, colour=False, stathead=None,\n"
       "                 texture=False):")
assert old in s, "batcher sig"
s = s.replace(old, new, 1)
old = """        self.stathead = stathead
        self.training_dropout"""
new = """        self.stathead = stathead
        self.texture = texture
        self.training_dropout"""
assert old in s, "batcher init"
s = s.replace(old, new, 1)
old = """            stathead=(model.stats if hasattr(model, "stats") else None),
        )"""
new = """            stathead=(model.stats if hasattr(model, "stats") else None),
            texture=getattr(model, "needs_texture", False),
        )"""
assert old in s, "batcher kwarg"
s = s.replace(old, new, 1)
p.write_text(s)
print("wired texture features into the batcher")

# ---- evaluator -----------------------------------------------------------------------
p = W / "pbrnet" / "evaluate.py"
s = p.read_text()
old = """        if colour:
            out = np.concatenate([out, D.colour_feats(torch.from_numpy(out)).numpy()], 1)"""
new = """        if colour:
            out = np.concatenate([out, D.colour_feats(torch.from_numpy(out)).numpy()], 1)
        if texture:
            out = np.concatenate([out, D.texture_feats(torch.from_numpy(out[:, :672])).numpy()], 1)"""
assert old in s, "eval append"
s = s.replace(old, new, 1)
s = s.replace("def _descriptors(points, mode, stats=False, colour=False):",
              "def _descriptors(points, mode, stats=False, colour=False, texture=False):")
s = s.replace(
    'desc = _descriptors(pts, mode, getattr(model, "needs_stats", False), getattr(model, "needs_colour", False))',
    'desc = _descriptors(pts, mode, getattr(model, "needs_stats", False), getattr(model, "needs_colour", False), getattr(model, "needs_texture", False))',
)
p.write_text(s)
print("wired texture features into the evaluator")
