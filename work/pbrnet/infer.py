"""Inference helpers: exact native boundary handling for both wrapping modes.

The domain rule is uniform for every model: the region of interest is embedded in a canvas
that continues the image with the requested boundary rule (periodic or replicated) and that
is at least two `radius` wider on every side.  The canvas is additionally grown to a
multiple of `MUL` so the internal stride-2 decimation never needs a ragged pad; for the
periodic rule the extra columns are still exactly the periodic extension, so the interior
of the canvas is bit-identical to the infinite periodic domain.  The centre is cropped back
out, so receptive-field radius + 1 keeps every hole and seam out of the result.
"""
from __future__ import annotations

import numpy as np
import torch

from . import descriptor as D

MUL = 16


def _idx(n, start, count, size, mode):
    i = np.arange(start, start + count)
    if mode == "circular":
        return np.mod(i, size)
    return np.clip(i, 0, size - 1)


def canvas_size(n, radius):
    want = n + 2 * radius
    return (want + MUL - 1) // MUL * MUL


def extract(img, y0, x0, size, radius, mode):
    """img [3,H,W] -> canvas [3, cy, cx] with the requested boundary rule."""
    sy, sx = size if isinstance(size, (tuple, list)) else (size, size)
    H, W = img.shape[-2:]
    cy, cx = canvas_size(sy, radius), canvas_size(sx, radius)
    iy = torch.from_numpy(_idx(H, y0 - radius, cy, H, mode)).long()
    ix = torch.from_numpy(_idx(W, x0 - radius, cx, W, mode)).long()
    return img[:, iy][:, :, ix]


@torch.no_grad()
def set_global(model, img):
    """Global context vector from the whole image (fixed 64x64 thumbnail)."""
    if not getattr(model, "has_global", False):
        return
    model.eval()
    th = torch.nn.functional.adaptive_avg_pool2d(img[None], 64)
    g = model.gview(th)
    if getattr(model, "gh", None) is not None:
        g = model.gh(g)
    model.set_global(g)


@torch.no_grad()
def predict_region(model, img, y0, x0, size, mode="circular"):
    """Predict the [y0,x0,y0+size,x0+size] region of `img` ([3,H,W] in [0,1]).

    Models that emit only their valid interior (`valid_out`, e.g. `BlockUNet`) already return one
    output per requested pixel when the canvas is `size + 2*radius`; the leading `size` block of
    their output is exactly the requested region, because the canvas starts `radius` before it.
    """
    model.eval()
    model.pad_mode = mode
    r = model.radius
    sy, sx = size if isinstance(size, (tuple, list)) else (size, size)
    canvas = extract(img, y0, x0, (sy, sx), r, mode)[None]
    if getattr(model, "desc_dim", 0):
        # the 672-d multi-octave descriptor + the 192 thumbnail values at the output pixels
        from . import descriptor as D
        ctx = getattr(model, "desc_ctx", 0)
        if ctx:
            r2 = ctx // 2
            canvas2 = extract(img, y0, x0, (sy, sx), r2, mode)[None]
            cy, cx = canvas2.shape[-2:]
            ys = torch.arange(r2, r2 + sy).repeat_interleave(sx)
            xs = torch.arange(r2, r2 + sx).repeat(sy)
        else:
            canvas2 = canvas
            cy, cx = canvas.shape[-2:]
            bh, bw = cy - 240, cx - 240
            ys = torch.arange(r, r + bh).repeat_interleave(bw)
            xs = torch.arange(r, r + bw).repeat(bh)
        pyr = D.build_pyramid(canvas2, mode)
        desc = D.sample_exact(pyr, ys, xs, cy, cx, mode, torch.full((len(ys),), 0.5))
        desc = torch.cat([desc, D.colour_feats(desc)], 1)
        tv = _thumb(img, 8).reshape(1, -1).expand(desc.shape[0], -1)
        model._desc = torch.cat([desc, tv], 1)
    out = model.predict(canvas)[0]
    if getattr(model, "valid_out", 0):
        return out[:, :sy, :sx]
    return out[:, r : r + sy, r : r + sx]


@torch.no_grad()
def predict_full(model, img, mode="circular", tile=512, reset_global=True):
    """Full-resolution prediction; tiles with exact halos when `tile` > 0."""
    model.eval()
    model.pad_mode = mode
    if reset_global:
        set_global(model, img)
    H, W = img.shape[-2:]
    if tile <= 0:
        return predict_region(model, img, 0, 0, (H, W), mode)
    out = torch.zeros(3, H, W)
    for y0 in range(0, H, tile):
        for x0 in range(0, W, tile):
            h, w = min(tile, H - y0), min(tile, W - x0)
            out[:, y0 : y0 + h, x0 : x0 + w] = predict_region(model, img, y0, x0, (h, w), mode)
    return out


def _stats(img, mode):
    from build_stats import stats_from_image

    return stats_from_image(img[None], mode)


@torch.no_grad()
def descriptor_at(img, ys, xs, mode="circular", hint=0.5, pyr=None):
    """Baseline input: the fixed 672-d descriptor at absolute pixel coordinates."""
    if pyr is None:
        pyr = D.build_pyramid(img[None], mode)
    n = len(ys)
    h = torch.full((n,), float(hint))
    return D.sample(pyr, torch.as_tensor(ys).long(), torch.as_tensor(xs).long(), mode, h)


def _thumb(img, size=8):
    """The per-set summary as values: an 8x8 box-mean thumbnail of the image, flattened to 192.

    Matches `work/build_thumbs.py:box_thumb` - the same block edges, computed on the [0, 1] image - so the
    quantity the model was trained on and the one it is given at inference are the same function of the
    image. Unlike the old 54-number statistics this is a set of colour values, so it is augmented in
    training by the same per-pixel function the samples get.
    """
    h, w = img.shape[-2:]
    ys = np.linspace(0, h, size + 1).astype(int)
    xs = np.linspace(0, w, size + 1).astype(int)
    out = torch.empty(size, size, 3)
    for i in range(size):
        y0, y1 = int(ys[i]), int(max(ys[i + 1], ys[i] + 1))
        for j in range(size):
            x0, x1 = int(xs[j]), int(max(xs[j + 1], xs[j] + 1))
            out[i, j] = img[:, y0:y1, x0:x1].mean((1, 2))
    return out.reshape(1, -1)


def image_summary(model, img, mode):
    thumb_dim = getattr(model, "thumb_dim", 0)
    if thumb_dim:
        return _thumb(img, round((thumb_dim / 3) ** 0.5))
    if getattr(model, "needs_stats", False):
        return _stats(img, mode)[None]
    return None


@torch.no_grad()
def _full_descriptor(model, img, mode, rows=16, hint=0.5):
    """The baseline's exact-domain path.

    The octave pyramid is built on an explicitly extended image (`EXT` pixels of the run's
    domain rule on every side) and is then sampled at wrapped / edge coordinates of the
    *original* domain.  The pyramid's local support is ~16 px, so the extension radius makes
    every level an exact function of the extended domain, and both boundary modes are exact.
    """
    model.eval()
    H, W = img.shape[-2:]
    pyr = D.build_pyramid(D.extend_img(img[None], mode), mode)
    st = image_summary(model, img, mode)
    colour = bool(getattr(model, "needs_colour", False))
    out = torch.zeros(3, H, W)
    for y0 in range(0, H, rows):
        y1 = min(H, y0 + rows)
        ys = torch.arange(y0, y1).repeat_interleave(W)
        xs = torch.arange(0, W).repeat(y1 - y0)
        d = D.sample_exact(pyr, ys, xs, H, W, mode, torch.full((len(ys),), float(hint)))
        if colour:
            d = torch.cat([d, D.colour_feats(d)], 1)
        if st is not None:
            d = torch.cat([d, st.expand(len(ys), -1)], 1)
        if hasattr(model, "stathead"):
            # whole-image 32x32 thumbnail -> frozen per-material output statistics
            th = torch.nn.functional.adaptive_avg_pool2d(img[None], 32)
            with torch.no_grad():
                s9 = model.stats(th)
            d = torch.cat([d, s9.expand(len(ys), -1)], 1)
        out[:, y0:y1] = model.predict(d).reshape(y1 - y0, W, 3).permute(2, 0, 1)
    return out


@torch.no_grad()
def blended_input_map(model, img, mode="circular", stride=2, rows=16, coarse_out=False):
    """Reduced-rate prediction where the blended quantity is the model's *input*, not its output.

    Kept as the record of a measured dead end (section 8.11): with ``coarse_out=False`` the network
    still runs per pixel on blended raw samples, which is 8-12 % faster and moves the output by more
    than the model's own error on some textures.  With ``coarse_out=True`` it is the same reduced-rate
    prediction as ``coarse_map`` but builds a 672-channel field first, so it uses far more memory for
    the same answer.  Use ``coarse_map``.
    """
    model.eval()
    H, W = img.shape[-2:]
    pyr = D.build_pyramid(D.extend_img(img[None], mode), mode)
    field, (ny, nx) = D.sampled_field(pyr, H, W, mode, stride)
    st = image_summary(model, img, mode)
    colour = bool(getattr(model, "needs_colour", False))

    def finish(d):
        if colour:
            d = torch.cat([d, D.colour_feats(d)], 1)
        if st is not None:
            d = torch.cat([d, st.expand(len(d), -1)], 1)
        return d

    if coarse_out:
        d = finish(field.reshape(-1, field.shape[-1]))
        outs = []
        for s in range(0, len(d), 8192):
            outs.append(model.predict(d[s : s + 8192]))
        y = torch.cat(outs, 0).reshape(ny, nx, 3)
        return D.upscale_map(y, H, W)

    out = torch.zeros(3, H, W)
    for y0 in range(0, H, rows):
        y1 = min(H, y0 + rows)
        ys = torch.arange(y0, y1).repeat_interleave(W)
        xs = torch.arange(0, W).repeat(y1 - y0)
        d = finish(D.blend_sampled(field, ys, xs, H, W, mode, stride))
        out[:, y0:y1] = model.predict(d).reshape(y1 - y0, W, 3).permute(2, 0, 1)
    return out


@torch.no_grad()
def coarse_map(model, img, mode="circular", stride=2, block=32, rows=16, hint=0.5):
    """Predict every `stride`-th pixel, then blend the three maps to full resolution.

    This is a prediction at a reduced rate - a quarter as many pixels at stride 2 - not a cheaper
    feature.  Each predicted pixel still reads its own full-resolution neighbourhood; only the set of
    pixels receiving a prediction is thinned.  Nothing large is materialised: rows of input numbers are
    computed in blocks and only the 3-channel prediction is kept, so memory stays flat in the rate.
    """
    model.eval()
    H, W = img.shape[-2:]
    pyr = D.build_pyramid(D.extend_img(img[None], mode), mode)
    st = image_summary(model, img, mode)
    colour = bool(getattr(model, "needs_colour", False))
    ny = (H + stride - 1) // stride + 1
    nx = (W + stride - 1) // stride + 1
    ys_nodes = torch.arange(ny) * stride
    xs_nodes = torch.arange(nx) * stride
    coarse = torch.zeros(ny, nx, 3)
    for b0 in range(0, ny, block):
        b1 = min(ny, b0 + block)
        gy, gx = torch.meshgrid(ys_nodes[b0:b1], xs_nodes, indexing="ij")
        gy, gx = gy.reshape(-1), gx.reshape(-1)
        d = D.sample_exact(pyr, gy, gx, H, W, mode, torch.full((len(gy),), float(hint)))
        if colour:
            d = torch.cat([d, D.colour_feats(d)], 1)
        if st is not None:
            d = torch.cat([d, st.expand(len(d), -1)], 1)
        outs = []
        for s in range(0, len(d), 8192):
            outs.append(model.predict(d[s : s + 8192]))
        coarse[b0:b1] = torch.cat(outs, 0).reshape(b1 - b0, nx, 3)

    out = torch.zeros(3, H, W)
    for y0 in range(0, H, rows):
        y1 = min(H, y0 + rows)
        ys = torch.arange(y0, y1).repeat_interleave(W)
        xs = torch.arange(0, W).repeat(y1 - y0)
        out[:, y0:y1] = D.blend_sampled(coarse, ys, xs, H, W, mode, stride).reshape(
            y1 - y0, W, 3
        ).permute(2, 0, 1)
    return out


@torch.no_grad()
def full_map(model, img, mode="circular", tile=512, rows=16, reset_global=True,
             hint=0.5):
    """Resolution-exact full-image prediction for any registered model."""
    if getattr(model, "descriptor_model", False):
        return _full_descriptor(model, img, mode, rows, hint=hint)
    return predict_full(model, img, mode, tile, reset_global)




