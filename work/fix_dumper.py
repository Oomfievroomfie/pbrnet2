from pathlib import Path

p = Path("work/dump_expected_feat.py")
s = p.read_text(encoding="utf-8")
old = 'img = torch.from_numpy(crop.astype("float32") / 255.0)'
assert s.count(old) == 1
s = s.replace(old, 'img = torch.from_numpy(crop.astype("float32") / 255.0).permute(2, 0, 1)')
p.write_text(s, encoding="utf-8")
print("dumper now passes a [3,H,W] image")
