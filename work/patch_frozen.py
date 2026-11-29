"""Use the offline-trained, frozen statistics head as conditioning.

`--stat_ckpt` loads the StatHead weights into any model that has one and disables their gradients, so
the converter sees a fixed per-material prior. The head is also re-plumbed through the shared
pbrnet.stathead.StatHead module so the saved state_dict keys match.
"""
from pathlib import Path

W = Path(__file__).parent

# ---- models: use the shared StatHead module ------------------------------------------
p = W / "pbrnet" / "models.py"
s = p.read_text()
old = """        self.sc = nn.ModuleList([
            nn.Conv2d(3, hid, 3, stride=2, padding=1, bias=False),
            nn.Conv2d(hid, hid + 4, 3, stride=2, padding=1, bias=False),
            nn.Conv2d(hid + 4, 24, 3, stride=2, padding=1, bias=False),
        ])
        self.sb = nn.ModuleList([nn.BatchNorm2d(hid), nn.BatchNorm2d(hid + 4), nn.BatchNorm2d(24)])
        self.shead = nn.Linear(4 * 4 * 24, self.stat_dim)"""
new = """        self.stathead = StatHead(hid=hid, out_dim=self.stat_dim)"""
n = s.count(old)
assert n == 2, f"expected 2 stat-head definitions, found {n}"
s = s.replace(old, new)
old = """        h = thumb
        for c, b in zip(self.sc, self.sb):
            h = F.relu(b(c(h)), inplace=True)
        return self.shead(h.flatten(1))"""
n2 = s.count(old)
assert n2 == 2, f"expected 2 stats() bodies, found {n2}"
s = s.replace(old, "        return self.stathead(thumb)")
assert "from .stathead import StatHead" not in s
s = s.replace("import torch.nn.functional as F", "import torch.nn.functional as F\n\nfrom .stathead import StatHead", 1)
p.write_text(s)
print("models.py now uses the shared StatHead")

# ---- trainer: load and freeze --------------------------------------------------------
p = W / "train.py"
s = p.read_text()
old = """    model.train()"""
new = """    if args.stat_ckpt:
        import torch as _t

        ck = _t.load(args.stat_ckpt)
        sd = ck["state_dict"] if isinstance(ck, dict) and "state_dict" in ck else ck
        missing = model.stathead.load_state_dict(sd)
        for p_ in model.stathead.parameters():
            p_.requires_grad_(False)
        model.stathead.eval()
        print(f"  loaded frozen statistics head from {args.stat_ckpt} "
              f"(its own full-set MSE {ck.get('train_mse', float('nan')):.6f}) {missing}")
    model.train()"""
assert old in s, "train hook"
s = s.replace(old, new, 1)
old = """    p.add_argument("--stat_lambda", type=float, default=0.0, help="weight of the output-statistics head loss")"""
new = """    p.add_argument("--stat_lambda", type=float, default=0.0, help="weight of the output-statistics head loss")
    p.add_argument("--stat_ckpt", default=None, help="frozen pre-trained statistics head to condition on")"""
assert old in s, "argparse"
s = s.replace(old, new, 1)
p.write_text(s)
print("train.py can load and freeze the stats head")
