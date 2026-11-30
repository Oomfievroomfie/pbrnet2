from pathlib import Path

p = Path("pbrnet/models.py")
s = p.read_text(encoding="utf-8")
old = '    "descrconvgate_stat9hint": DescrConvGateStat9Hint,'
assert s.count(old) == 1
s = s.replace(old, old + '\n    "descrconvgate_stat9hint2": DescrConvGateStat9HintOverride,')
p.write_text(s, encoding="utf-8")
print("registered descrconvgate_stat9hint2")
