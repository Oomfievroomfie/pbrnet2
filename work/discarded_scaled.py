"""Scaled-sigmoid versions of the designs that were discarded under the saturated head."""
from pathlib import Path

W = Path(__file__).parent
p = W / "pbrnet" / "models.py"
s = p.read_text()

anchor = "class DescrGlobalNet(DescriptorMLP):"
assert s.count(anchor) == 1
add = '''class DescrConvGateStatClassScaled(DescrConvGateStatClass):
    """The frozen-statistics gate prior on the live-gradient head (section 8.10, retested)."""

    out_act = "scaled"


class DescrTexGateScaled(DescrTexGateNet):
    """Per-octave texture MAD features with the scaled head (section 8.8, retested)."""

    out_act = "scaled"


''' + anchor
s = s.replace(anchor, add, 1)

old = '''    "descrconvgate_scaled": DescrConvGateScaled,'''
new = '''    "descrconvgate_scaled": DescrConvGateScaled,
    "descrconvgategate_scaled": DescrConvGateStatClassScaled,
    "descrtex_scaled": DescrTexGateScaled,'''
assert s.count(old) == 1
s = s.replace(old, new)
p.write_text(s)
print("scaled variants of the discarded designs added")
