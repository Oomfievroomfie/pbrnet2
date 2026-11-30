from pathlib import Path

p = Path("web/template.html")
s = p.read_text(encoding="utf-8")
old = '<option value="1">every pixel (slowest, sharpest)</option>'
if old not in s:
    old = '<option value="1" selected>every pixel</option>'
new = '<option value="1">every pixel (slowest, sharpest)</option>'
assert s.count(old) == 1, s.count(old)
s = s.replace(old, new)
old2 = '<option value="2">every 2nd, blended (3.7x faster)</option>'
assert s.count(old2) == 1
s = s.replace(old2, '<option value="2" selected>every 2nd, blended (3.7x faster)</option>')
p.write_text(s, encoding="utf-8")
print("default rate is 2")
