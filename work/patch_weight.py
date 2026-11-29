"""Wire mix-aware set weights into both samplers, behind --weighted."""
from pathlib import Path

W = Path(__file__).parent
p = W / "train.py"
s = p.read_text()

anchor = "def smooth_l1(pred, tgt, beta):"
helper = '''def load_set_weights():
    """Per-set sampling weights from work/build_weights.py (1.0 = uniform)."""
    f = ROOT / "data" / "set_weight.json"
    if not f.exists():
        return {}
    return json.loads(f.read_text())


def set_weight_vector(sets, tab):
    return np.array([tab.get(e["set"], 1.0) for e in sets], dtype=np.float64)


def smooth_l1(pred, tgt, beta):'''
assert anchor in s, "anchor"
s = s.replace(anchor, helper, 1)

old = """        self.stats = stats
        self.colour = colour"""
new = """        self.stats = stats
        self.colour = colour
        self.cumw = None"""
assert old in s, "pool init"
s = s.replace(old, new)

old = """    def sample(self):
        n = self.bs
        sel = self.idx[self.rng.integers(0, len(self.idx), n)]"""
new = """    def sample(self):
        n = self.bs
        if self.cumw is not None:
            u = self.rng.random(n) * self.cumw[-1]
            sel = self.idx[np.searchsorted(self.cumw, u)]
        else:
            sel = self.idx[self.rng.integers(0, len(self.idx), n)]"""
assert old in s, "pool sample"
s = s.replace(old, new)

old = """    if getattr(model, "descriptor_model", False):
        batcher = PoolBatcher("""
new = """    wtab = load_set_weights() if args.weighted else {}
    if getattr(model, "descriptor_model", False):
        batcher = PoolBatcher("""
assert old in s, "pool construct"
s = s.replace(old, new)

old = """        px_per_step = args.bs_pixels
        steps = int(args.budget / px_per_step)"""
new = """        if wtab:
            w = set_weight_vector(DT.load_sets(), wtab)[batcher.setidx]
            batcher.cumw = np.cumsum(w / w.sum())
            print(f"  weighted sampling: weights {w.min():.2f}..{w.max():.2f} over {len(batcher.idx)} rows")
        px_per_step = args.bs_pixels
        steps = int(args.budget / px_per_step)"""
assert old in s, "pool weights"
s = s.replace(old, new)

old = """        sampler = DT.TrainSampler(train_sets, crop=args.crop, seed=args.seed)"""
new = """        sampler = DT.TrainSampler(train_sets, crop=args.crop, seed=args.seed)
        if wtab:
            w = set_weight_vector(train_sets, wtab)
            sampler.pset = w / w.sum()
            print(f"  weighted sampling: weights {w.min():.2f}..{w.max():.2f}")"""
assert old in s, "sampler weights"
s = s.replace(old, new)

old = """    p.add_argument("--gdim", type=int, default=None)"""
new = """    p.add_argument("--gdim", type=int, default=None)
    p.add_argument("--weighted", action="store_true", help="mix-aware per-set sampling weights")"""
assert old in s, "argparse"
s = s.replace(old, new)

p.write_text(s)
print("patched train.py")

# TrainSampler probability hook lives in pbrnet/data.py
p = W / "pbrnet" / "data.py"
d = p.read_text()
old = """        self.rng = np.random.default_rng(seed)
        self.aug = aug"""
new = """        self.rng = np.random.default_rng(seed)
        self.pset = None
        self.aug = aug"""
assert old in d, "data init"
d = d.replace(old, new)
old = """    def sample(self, k=0):
        n = len(self.sets)
        idx = self.rng.integers(0, n, size=k)"""
new = """    def sample(self, k=0):
        n = len(self.sets)
        if self.pset is not None:
            idx = self.rng.choice(n, size=k, p=self.pset)
        else:
            idx = self.rng.integers(0, n, size=k)"""
assert old in d, "data sample"
d = d.replace(old, new)
p.write_text(d)
print("patched data.py")
