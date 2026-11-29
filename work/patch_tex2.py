"""Compute the texture features from the un-augmented descriptor.

The blur augmentation replaces the fine 9x9 octave with a blurred copy on half the samples, which
changes its MAD enormously and independently of the label. Building the texture feature after that
augmentation makes it encode "was this sample blurred" instead of "is this material micro-textured",
and metalness training stalls. The feature is a separate input channel, so it should describe the
material, not the augmentation.
"""
from pathlib import Path

W = Path(__file__).parent

p = W / "pbrnet" / "descriptor.py"
s = p.read_text()
old = "def texture_feats(desc, scale=2.0):"
new = '''def texture_feats_rgb(rgb, scale=2.0):
    """(N, 223, 3) sampled colour grid -> (N, 27) per-octave MAD, per channel."""
    out = []
    for base, n in zip(BASES, GRIDS):
        v = rgb[:, base : base + n * n, :]
        out.append((v - v.mean(1, keepdim=True)).abs().mean(1))
    return torch.cat(out, 1) * scale


def texture_feats(desc, scale=2.0):'''
assert old in s
s = s.replace(old, new, 1)
old = """    rgb = desc[:, 3:].reshape(desc.shape[0], 223, 3)
    out = []
    for base, n in zip(BASES, GRIDS):
        v = rgb[:, base : base + n * n, :]
        out.append((v - v.mean(1, keepdim=True)).abs().mean(1))
    return torch.cat(out, 1) * scale"""
new = """    return texture_feats_rgb(desc[:, 3:].reshape(desc.shape[0], 223, 3), scale)"""
assert old in s
s = s.replace(old, new, 1)
p.write_text(s)
print("refactored texture_feats")

p = W / "train.py"
s = p.read_text()
old = """        # blurred fine 9x9 patch"""
new = """        tex_src = rgb.copy() if self.texture else None
        # blurred fine 9x9 patch"""
assert old in s
s = s.replace(old, new, 1)
old = """        if self.texture:
            d = torch.cat([d, D.texture_feats(d[:, :672])], 1)"""
new = """        if self.texture:
            d = torch.cat([d, D.texture_feats_rgb(torch.from_numpy(tex_src))], 1)"""
assert old in s
s = s.replace(old, new, 1)
p.write_text(s)
print("batcher now uses the pre-blur descriptor for texture features")
