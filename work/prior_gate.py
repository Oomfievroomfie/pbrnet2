"""A gate driven by the generalising prior alone: two parameters, no whole-texture fingerprint.

The shipped gate reads all 54 whole-texture statistics through a 54->32->1 MLP (1 793 parameters) for
one scalar decision. That is enough capacity to key on material identity, which is why the memorised
statistics head helped it (8.14) and why it will not transfer to materials outside the 384.

This gate reads one number - the prevalence predicted by the 7-parameter ridge prior validated at
0.784x the fold mean under family-grouped holdout - through a 1->1 map (2 parameters). It cannot
memorise anything.
"""
from pathlib import Path

W = Path(__file__).parent
p = W / "pbrnet" / "models.py"
s = p.read_text()

anchor = "class DescrGlobalNet(DescriptorMLP):"
assert s.count(anchor) == 1
new = '''class DescrConvGatePrior(DescrConvGateNet):
    """Gate on the generalising metalness-prevalence prior alone (2 parameters).

    The prior is computed from the same 54 whole-texture statistics the model already receives, using
    fixed coefficients fitted in work/fit_prior.py: six image statistics (luma, saturation,
    fine-scale energy, coarse luma, channel spread, chroma ratio) into a ridge regression whose
    family-grouped cross-validation is 0.784x the fold mean.  Nothing here can memorise a material.
    """

    out_act = "scaled"

    def __init__(self, hidden=(192, 128, 64, 64), hid=12):
        super().__init__(hidden, hid)
        ck = np.load(Path(__file__).resolve().parent.parent.parent / "data" / "prior_ridge.npz")
        self.register_buffer("prior_mu", torch.from_numpy(ck["mu"]))
        self.register_buffer("prior_sd", torch.from_numpy(ck["sd"]))
        self.register_buffer("prior_w", torch.from_numpy(ck["w"]))
        self.g1 = nn.Linear(1, 1)
        nn.init.zeros_(self.g1.weight)
        nn.init.constant_(self.g1.bias, 2.0)

    def prior(self, gstats):
        """gstats [N,54] -> predicted metalness prevalence [N]."""
        g = gstats
        luma = g[:, 0:3].mean(1)
        mx = g[:, 0:3].max(1)
        mn = g[:, 0:3].min(1)
        sat = (mx - mn) / mx.clamp_min(1e-6)
        fine = g[:, 3:6].mean(1)
        coarse = g[:, 24:27].mean(1)
        spread = g[:, 0:3].std(1)
        chroma = mx / g[:, 0:3].mean(1).clamp_min(1e-6)
        f = torch.stack([luma, sat, fine, coarse, spread, chroma], 1)
        z = (f - self.prior_mu) / self.prior_sd
        z = torch.cat([z, torch.ones(z.shape[0], 1)], 1)
        return (z @ self.prior_w).clamp(0.0, 1.0)

    def gate(self, x):
        p = self.prior(x[:, 699:]).unsqueeze(1)
        return torch.sigmoid(self.g1(p))


''' + anchor
s = s.replace(anchor, new, 1)

old = '''    "descrconvgate_scaled": DescrConvGateScaled,'''
new = '''    "descrconvgate_scaled": DescrConvGateScaled,
    "descrconvgate_prior": DescrConvGatePrior,'''
assert s.count(old) == 1
s = s.replace(old, new)

if "\nimport numpy as np" not in s:
    s = s.replace("import torch\n", "import numpy as np\nimport torch\n", 1)
if "from pathlib import Path" not in s:
    s = s.replace("import torch\n", "from pathlib import Path\n\nimport torch\n", 1)
p.write_text(s)
print("gate-on-prior added")
