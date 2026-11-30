from pathlib import Path

p = Path("pbrnet/evaluate.py")
s = p.read_text(encoding="utf-8")
old = 'def build_descriptor_cache(spec_names, splits, mode="circular", verbose=True):'
assert s.count(old) == 1
s = s.replace(old, 'def build_descriptor_cache(spec_names, splits, mode="circular", verbose=True, hint=0.5):')
# the inner descriptor build and the key must use the same hint
s = s.replace('torch.full((len(p["ys"]),), float(hint)),',
              'torch.full((len(p["ys"]),), float(hint)),')
p.write_text(s, encoding="utf-8")
print("build_descriptor_cache takes a hint")
