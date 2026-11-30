from pathlib import Path

p = Path("pbrnet/models.py")
s = p.read_text()
bad = '''class DescrConvGateGain(DescrConvGateNet):
    """The recommended design plus the per-channel logit gain."""

    out_gain = True


'''
assert s.count(bad) == 1, s.count(bad)
s = s.replace(bad, "")
anchor = "class DescrGlobalNet(DescriptorMLP):"
assert s.count(anchor) == 1
s = s.replace(anchor, '''class DescrConvGateGain(DescrConvGateNet):
    """The recommended design plus the per-channel logit gain (3x1 before the sigmoid)."""

    out_gain = True


''' + anchor, 1)
p.write_text(s)
print("moved DescrConvGateGain after its parent")
