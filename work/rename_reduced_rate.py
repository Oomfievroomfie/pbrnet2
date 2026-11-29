"""Rename the reduced-rate path in plain image terms and stop measuring variants of the reference.

The 672 input numbers are raw colour samples, so there is no "descriptor field" here: the only
quantity these helpers reduce is how many pixels receive a prediction.
"""
from pathlib import Path

W = Path(__file__).parent

p = W / "pbrnet" / "descriptor.py"
s = p.read_text()
old = '''def coarse_field(pyr, H, W, mode, stride, hint=0.5):
    """Descriptor evaluated on a lattice of every `stride`-th pixel.

    Nodes sit at coordinate k*stride, taken modulo H/W (circular) or clamped (replicate), so the
    lattice wraps with the image instead of assuming the size is a multiple of the stride - a
    688x567 texture is not divisible by 2.  Returns [ny, nx, 672] and the node coordinates.
    """'''
new = '''def sampled_field(pyr, H, W, mode, stride, hint=0.5):
    """The 672 input numbers at every `stride`-th pixel.

    These numbers are raw colour samples in a neighbourhood, not a compressed feature, so this is
    simply the model's input evaluated at a reduced set of pixels.  Positions sit at coordinate
    k*stride taken modulo H/W (circular) or clamped (replicate), so the sampling wraps with the image
    instead of assuming a size divisible by the stride - a 688x567 texture is not divisible by 2.
    Returns [ny, nx, 672].
    """'''
assert s.count(old) == 1
s = s.replace(old, new)

old = '''def blend_coarse(coarse, ys, xs, H, W, mode, stride):
    """Bilinear blend of the coarse lattice at arbitrary pixel coordinates.

    Node k*stride carries the exact descriptor, so the fractional weight is the *physical*
    distance to the next node divided by the stride; wrapping is handled by the lattice itself.
    """'''
new = '''def blend_sampled(field, ys, xs, H, W, mode, stride):
    """Bilinear blend of a field sampled every `stride`-th pixel, at arbitrary pixel coordinates.

    The fractional weight is the physical distance to the next sample divided by the stride, so the
    blend is anchored to where the samples actually are and handles wrapping by itself.
    """'''
assert s.count(old) == 1
s = s.replace(old, new)
s = s.replace('    ny, nx = coarse.shape[0], coarse.shape[1]', '    ny, nx = field.shape[0], field.shape[1]')
s = s.replace('    fy = (ys - ky * stride).to(coarse.dtype) / stride\n    fx = (xs - kx * stride).to(coarse.dtype) / stride',
              '    fy = (ys - ky * stride).to(field.dtype) / stride\n    fx = (xs - kx * stride).to(field.dtype) / stride')
s = s.replace('    a = coarse[ky, kx]\n    b = coarse[ky, kx1]\n    c = coarse[ky1, kx]\n    d = coarse[ky1, kx1]',
              '    a = field[ky, kx]\n    b = field[ky, kx1]\n    c = field[ky1, kx]\n    d = field[ky1, kx1]')

old = '''def upscale_map(y, H, W):
    """[ny, nx, C] -> [C, H, W] bilinear, for a prediction made on a coarse lattice."""'''
new = '''def upscale_map(y, H, W):
    """[ny, nx, C] -> [C, H, W] bilinear, for a prediction made at a reduced rate."""'''
assert s.count(old) == 1
s = s.replace(old, new)
p.write_text(s)
print("descriptor.py renamed")

p = W / "pbrnet" / "infer.py"
s = p.read_text()
s = s.replace('D.coarse_field(', 'D.sampled_field(').replace('D.blend_coarse(', 'D.blend_sampled(')

old = '''@torch.no_grad()
def stride_map(model, img, mode="circular", stride=2, rows=16, coarse_out=False):
    """Full-resolution output from descriptors computed on every `stride`-th pixel.

    `coarse_out=False`: interpolate the descriptor field, keep the per-pixel network, so only the
    finest octave's true per-pixel detail is lost.  `coarse_out=True`: run the network on the coarse
    lattice as well and upsample the three maps, which is where the 4x speed is.
    """'''
new = '''@torch.no_grad()
def blended_input_map(model, img, mode="circular", stride=2, rows=16, coarse_out=False):
    """Reduced-rate prediction where the blended quantity is the model's *input*, not its output.

    Kept as the record of a measured dead end (section 8.11): with ``coarse_out=False`` the network
    still runs per pixel on blended raw samples, which is 8-12 % faster and moves the output by more
    than the model's own error on some textures.  With ``coarse_out=True`` it is the same reduced-rate
    prediction as ``coarse_map`` but builds a 672-channel field first, so it uses far more memory for
    the same answer.  Use ``coarse_map``.
    """'''
assert s.count(old) == 1
s = s.replace(old, new)

old = '''@torch.no_grad()
def coarse_map(model, img, mode="circular", stride=2, block=32, rows=16):
    """Predict on every `stride`-th pixel with *exact* descriptors, then blend to full resolution.

    Only the output resolution drops; every descriptor is the real one, so nothing the network was
    trained on is shifted.  The descriptor field is never materialised: coarse rows are computed in
    blocks and only the 3-channel coarse prediction is kept, so memory stays flat.
    """'''
new = '''@torch.no_grad()
def coarse_map(model, img, mode="circular", stride=2, block=32, rows=16):
    """Predict every `stride`-th pixel, then blend the three maps to full resolution.

    This is a prediction at a reduced rate - a quarter as many pixels at stride 2 - not a cheaper
    feature.  Each predicted pixel still reads its own full-resolution neighbourhood; only the set of
    pixels receiving a prediction is thinned.  Nothing large is materialised: rows of input numbers are
    computed in blocks and only the 3-channel prediction is kept, so memory stays flat in the rate.
    """'''
assert s.count(old) == 1
s = s.replace(old, new)
p.write_text(s)
print("infer.py renamed")

# call sites
for name in ("eval_coarse2.py", "test_coarse.py", "test_stride2.py", "test_boundary_coarse.py",
             "look_coarse.py", "zoom_coarse.py", "bench_coarse.py", "debug_wrap.py", "compare_infer.py"):
    f = W / name
    if not f.exists():
        continue
    f.write_text(f.read_text()
                 .replace("INF.stride_map(", "INF.blended_input_map(")
                 .replace("D.coarse_field(", "D.sampled_field(")
                 .replace("D.blend_coarse(", "D.blend_sampled("))
print("call sites updated")
