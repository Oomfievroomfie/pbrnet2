from pathlib import Path

p = Path("saturation.py")
s = p.read_text()
old = '    "r28_sigmoid_ft": "sigmoid",'
assert s.count(old) == 1
s = s.replace(old, old + '\n    "r29_scaled_w2": "scaled",\n    "r29_scaled_tex": "scaled",\n    "r29_scaled_statgate": "scaled",')
p.write_text(s)
print("added the retests")
