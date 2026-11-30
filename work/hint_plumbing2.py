from pathlib import Path

W = Path(__file__).parent
p = W / "pbrnet" / "evaluate.py"
s = p.read_text(encoding="utf-8")

subs = [
    ('def _descriptors(points, mode, stats=False, colour=False, texture=False):',
     'def _descriptors(points, mode, stats=False, colour=False, texture=False, hint=0.5):'),
    ('def _descriptors_cached(points, mode="circular", stats=False, colour=False, texture=False):',
     'def _descriptors_cached(points, mode="circular", stats=False, colour=False, texture=False, hint=0.5):'),
    ('def evaluate(model, spec_name, splits, mode="circular", points=None):',
     'def evaluate(model, spec_name, splits, mode="circular", points=None, hint=0.5):'),
]
for old, new in subs:
    if s.count(old) == 1:
        s = s.replace(old, new)
        print("signature:", new.split("(")[0])

# every descriptor build that hardcodes 0.5 must honour `hint`
s = s.replace('torch.full((len(p["ys"]),), 0.5),', 'torch.full((len(p["ys"]),), float(hint)),')
s = s.replace('f = CACHE / f"{_desc_key(pts, mode)}.npy"',
              'f = CACHE / f"{_desc_key(pts, mode, hint)}.npy"')
p.write_text(s, encoding="utf-8")
print("hint threaded through evaluate.py")
