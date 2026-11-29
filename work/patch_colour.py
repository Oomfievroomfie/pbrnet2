"""Wire the chroma features into PoolBatcher (train) and _descriptors (eval)."""
from pathlib import Path

W = Path(__file__).parent

p = W / "train.py"
s = p.read_text()
old = """        d = torch.from_numpy(np.concatenate([hint, rgb.reshape(n, -1)], 1))
        if self.stats:"""
new = """        d = torch.from_numpy(np.concatenate([hint, rgb.reshape(n, -1)], 1))
        if self.colour:
            d = torch.cat([d, D.colour_feats(d)], 1)
        if self.stats:"""
assert old in s
s = s.replace(old, new)
old = """    def __init__(self, train_sets, bs, seed=0, cfg=None, stats=False):
        cfg = cfg or {}
        self.stats = stats"""
new = """    def __init__(self, train_sets, bs, seed=0, cfg=None, stats=False, colour=False):
        cfg = cfg or {}
        self.stats = stats
        self.colour = colour"""
assert old in s
s = s.replace(old, new)
old = """            stats=getattr(model, "needs_stats", False),
        )"""
new = """            stats=getattr(model, "needs_stats", False),
            colour=getattr(model, "needs_colour", False),
        )"""
assert old in s
s = s.replace(old, new)
p.write_text(s)

p = W / "pbrnet" / "evaluate.py"
s = p.read_text()
old = """        arr = np.load(f, mmap_mode="r")
        if stats:
            arr = np.concatenate([np.asarray(arr, dtype=np.float32), np.load(sf)], 1)
        return arr"""
new = """        arr = np.load(f, mmap_mode="r")
        if stats:
            arr = np.concatenate([np.asarray(arr, dtype=np.float32), np.load(sf)], 1)
        if colour:
            arr = np.concatenate([np.asarray(arr, dtype=np.float32), D.colour_feats(torch.from_numpy(np.asarray(arr, dtype=np.float32))).numpy()], 1)
        return arr"""
assert old in s
s = s.replace(old, new)
s = s.replace("def _descriptors(points, mode, stats=False):", "def _descriptors(points, mode, stats=False, colour=False):")
s = s.replace(
    "    if f.exists() and (not stats or sf.exists()):",
    "    if f.exists() and (not stats or sf.exists()):\n        pass",
)
old = """        desc = _descriptors(pts, mode, getattr(model, "needs_stats", False))"""
new = """        desc = _descriptors(pts, mode, getattr(model, "needs_stats", False), getattr(model, "needs_colour", False))"""
assert old in s
s = s.replace(old, new)
p.write_text(s)
print("patched train.py and evaluate.py")
