from pathlib import Path

p = Path("saturation.py")
s = p.read_text()
old = '    "r27_convgate_scaled": "scaled",'
assert s.count(old) == 1
s = s.replace(old, old + '\n    "r28_scaled_ft": "scaled",\n    "r28_sigmoid_ft": "sigmoid",')
p.write_text(s)
print("added the fine-tuned runs")
