"""Let the metallicity hint be set at inference and in evaluation, instead of hardcoded 0.5.

Three places had it baked in: the full-image descriptor path, the reduced-rate path, and the evaluator's
descriptor build. The evaluator's cache key must include the hint, or a 0.5 evaluation would be reused
for a 0 or 1 run.
"""
from pathlib import Path

W = Path(__file__).parent

p = W / "pbrnet" / "infer.py"
s = p.read_text(encoding="utf-8")

old = 'def _full_descriptor(model, img, mode, rows=16):'
assert s.count(old) == 1
s = s.replace(old, 'def _full_descriptor(model, img, mode, rows=16, hint=0.5):')

assert s.count('torch.full((len(ys),), 0.5)') >= 1
s = s.replace('torch.full((len(ys),), 0.5)',
              'torch.full((len(ys),), float(hint))')

old = 'def full_map(model, img, mode="circular", tile=512, rows=16, reset_global=True):'
assert s.count(old) == 1
s = s.replace(old, 'def full_map(model, img, mode="circular", tile=512, rows=16, reset_global=True,\n             hint=0.5):')
old = '        return _full_descriptor(model, img, mode, rows)'
assert s.count(old) == 1
s = s.replace(old, '        return _full_descriptor(model, img, mode, rows, hint=hint)')

# the reduced-rate path
old = 'def coarse_map(model, img, mode="circular", stride=2, block=32, rows=16):'
assert s.count(old) == 1
s = s.replace(old, 'def coarse_map(model, img, mode="circular", stride=2, block=32, rows=16, hint=0.5):')
old = '        d = D.sample_exact(pyr, gy, gx, H, W, mode, torch.full((len(gy),), 0.5))'
assert s.count(old) == 1
s = s.replace(old, '        d = D.sample_exact(pyr, gy, gx, H, W, mode, torch.full((len(gy),), float(hint)))')
p.write_text(s, encoding="utf-8")
print("infer.py: hint is a parameter")

p = W / "pbrnet" / "evaluate.py"
s = p.read_text(encoding="utf-8")
old = 'def _desc_key(points, mode):'
assert s.count(old) == 1
s = s.replace(old, 'def _desc_key(points, mode, hint=0.5):')
old = '''            + mode.encode()
        ).hexdigest()[:16]'''
assert s.count(old) == 1
s = s.replace(old, '''            + mode.encode()
            + f"|{float(hint):.3f}".encode()
        ).hexdigest()[:16]''')
p.write_text(s, encoding="utf-8")
print("evaluate.py: cache key includes the hint")

p = W / "pbrnet" / "evaluate.py"
s = p.read_text(encoding="utf-8")
for old, new in (
    ('def _descriptors(points, mode="circular", stats=False, colour=False, texture=False):',
     'def _descriptors(points, mode="circular", stats=False, colour=False, texture=False, hint=0.5):'),
    ('def evaluate(model, spec_name, splits, mode="circular", points=None):',
     'def evaluate(model, spec_name, splits, mode="circular", points=None, hint=0.5):'),
):
    assert s.count(old) == 1, old
    s = s.replace(old, new)
p.write_text(s, encoding="utf-8")
print("evaluate.py: signatures accept hint")
