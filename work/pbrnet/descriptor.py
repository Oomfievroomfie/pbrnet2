"""The baseline's fixed 672-number multi-octave descriptor, and its training pool.

Level layout (from model_description.md section 3):
  3    global metallicity hint (replicated scalar)
  243  9x9 grid, step 1
  147  7x7 grid, step 2
  75   5x5 grid, step 4
  48   4x4 grid, step 8   (offsets -1,0,1,2  -> uncentred, as described)
  48   4x4 grid, step 16
  27   3x3 grid, step 32
  27   3x3 grid, step 64
  27   3x3 grid, step 128
  27   3x3 grid, step 256
Each level samples a bilinearly low-passed, re-upsampled copy of the image at the same
full-resolution pixel coordinate.
"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F

GRIDS = [9, 7, 5, 4, 4, 3, 3, 3, 3]
STEPS = [1, 2, 4, 8, 16, 32, 64, 128, 256]
DIM = 3 + sum(3 * n * n for n in GRIDS)


def level_offsets(n, step):
    if n == 4:
        idx = np.array([-1, 0, 1, 2])
    else:
        idx = np.arange(n) - (n - 1) / 2
    dy = np.repeat(idx * step, n)
    dx = np.tile(idx * step, n)
    return dy, dx


OFFSETS = [level_offsets(n, s) for n, s in zip(GRIDS, STEPS)]


def _boundary_pad(x, n_right, dim, mode):
    """Append `n_right` samples along `dim` using the run's domain rule."""
    if n_right == 0:
        return x
    d = dim % x.dim()
    n = x.shape[d]
    parts = [x]
    need = n_right
    while need > 0:
        if mode == "circular":
            take = min(need, n)
            parts.append(x.narrow(d, 0, take))
        else:
            take = 1
            parts.append(x.narrow(d, n - 1, 1))
        need -= take
    return torch.cat(parts, dim=d)


def _down2(x, mode):
    """Decimate the *extended* signal: append one surplus pair, then box-average.

    Keeping one surplus sample means the re-upsample below never has to invent a boundary
    value, which is exactly what makes decimate-then-replicate agree with
    replicate-then-decimate (i.e. the pyramid becomes a genuine function of the extended
    domain rather than of the finite array).
    """
    y = x
    if y.shape[-2] % 2:
        y = _boundary_pad(y, 1, 2, mode)
    if y.shape[-1] % 2:
        y = _boundary_pad(y, 1, 3, mode)
    y = _boundary_pad(y, 2, 2, mode)
    y = _boundary_pad(y, 2, 3, mode)
    return F.avg_pool2d(y, 2)


def _interleave(a, b, dim):
    return torch.stack([a, b], dim + 1).flatten(dim, dim + 1)


def _up2(x, size, mode):
    """Phase-0 bilinear re-upsample consuming the surplus sample produced by `_down2`.

    out[2i] = x[i], out[2i+1] = (x[i] + x[i+1]) / 2.  A phase-0 kernel (rather than the
    half-pixel-shifted default of `F.interpolate`) keeps the octave pyramid exactly
    translation-equivariant and co-registered with level 0.
    """
    y = x
    for dim in (2, 3):
        m = y.shape[dim] - 1
        a = y.narrow(dim, 0, m)
        b = 0.5 * (a + y.narrow(dim, 1, m))
        y = _interleave(a, b, dim)
    if y.shape[-2:] != tuple(size):
        y = y[:, :, : size[0], : size[1]]
    return y


def build_pyramid(img: torch.Tensor, mode: str = "circular", compact: bool = False) -> list:
    """img: [1,3,H,W] float. Returns 9 levels, each [1,3,H,W] blurred-and-reupsampled.

    `mode` selects the domain rule ('circular' or 'replicate'); with 'circular' every level is
    an exact function of the periodic extension of the image, so a wrapping result has no
    boundary phase error.

    With `compact=True` the returned list holds the input followed by the eight *half-size* arrays
    that each level is built from, instead of eight full-size copies: level k is `_up2(d_k)`, which
    is linear interpolation with node i at fine position 2i, so `sample_exact` can rebuild exactly
    the same value from d_k. At 2K that is 573 MB -> 118 MB of levels, bit-identically.
    """
    levels = [img]
    cur = img
    H, W = img.shape[-2:]
    for _ in range(1, 9):
        d = _down2(cur, mode)
        levels.append(d if compact else _up2(d, (H, W), mode))
        if not compact:
            cur = levels[-1]
        else:
            cur = _up2(d, (H, W), mode)
    return levels


def sample(levels, ys, xs, boundary="circular", hint=None) -> torch.Tensor:
    """ys, xs: [N] long. Returns [N, 672]."""
    H, W = levels[0].shape[-2:]
    out = []
    if hint is not None:
        out.append(hint[:, None].expand(-1, 3))
    for lv, (dy, dx) in zip(levels, OFFSETS):
        flat = lv[0].permute(1, 2, 0).reshape(-1, 3)  # H*W,3
        for a, b in zip(dy, dx):
            iy = ys + int(a)
            ix = xs + int(b)
            if boundary == "circular":
                iy = iy % H
                ix = ix % W
            else:
                iy = iy.clamp(0, H - 1)
                ix = ix.clamp(0, W - 1)
            out.append(flat[iy * W + ix])
    return torch.cat(out, 1)


# ------------------------------------------------------------------- exact-domain sampling
EXT = 128  # radius of the domain extension used when the pyramid must be exact at the border


def extend_img(img: torch.Tensor, mode: str, ext: int = EXT) -> torch.Tensor:
    """img [1,3,H,W] -> [1,3,H+2ext,W+2ext] continuing the image with the chosen rule."""
    H, W = img.shape[-2:]
    iy = torch.arange(-ext, H + ext)
    ix = torch.arange(-ext, W + ext)
    if mode == "circular":
        iy, ix = iy % H, ix % W
    else:
        iy, ix = iy.clamp(0, H - 1), ix.clamp(0, W - 1)
    return img[:, :, iy][:, :, :, ix]


def sample_exact_rowwise(pyr, ys, xs, H, W, mode, hint=None, ext: int = EXT) -> torch.Tensor:
    """Row-by-row reference assembly, kept for equality tests against the fast path.

    Indexes each level with 2-D coordinates directly.  Flattening a level per call
    (`permute(1,2,0).reshape(-1,3)`) copies the whole level because the permute is not
    contiguous - on a 1024^2 set that is 9 x 19 MB of pointless copying per image and it used to
    dominate the cost of building the evaluation cache.
    """
    out = []
    if hint is not None:
        out.append(hint[:, None].expand(-1, 3))
    for lv, (dy, dx) in zip(pyr, OFFSETS):
        v = lv[0]  # [3, He, We]
        for a, b in zip(dy, dx):
            yy = ys + int(a)
            xx = xs + int(b)
            if mode == "circular":
                yy, xx = yy % H, xx % W
            else:
                yy, xx = yy.clamp(0, H - 1), xx.clamp(0, W - 1)
            out.append(v[:, yy + ext, xx + ext].T)
    return torch.cat(out, 1)


# ---------------------------------------------------------------- derived colour features
def sample_exact(pyr, ys, xs, H, W, mode, hint=None, ext=EXT):
    """Same numbers as `sample_exact`, assembled with one gather per channel per level.

    The row-by-row version issues 223 small index_select calls and then concatenates 223 tensors, so
    once the row block is small - and small blocks are what the memory budget allows at 2K - it is
    dominated by per-call overhead rather than by the gathers themselves. This issues 3 gathers per
    level (27 total), writes into one preallocated tensor, and copies nothing large: every level is
    read through a flat view.
    """
    N = len(ys)
    ys = torch.as_tensor(ys)
    xs = torch.as_tensor(xs)
    parts = []
    if hint is not None:
        parts.append(hint[:, None].expand(-1, 3))
    for lv, (dy, dx) in zip(pyr, OFFSETS):
        v = lv[0]
        He, We = v.shape[-2], v.shape[-1]
        k = len(dy)
        yy = ys[:, None] + torch.as_tensor(dy)[None, :]
        xx = xs[:, None] + torch.as_tensor(dx)[None, :]
        if mode == "circular":
            yy, xx = yy % H, xx % W
        else:
            yy, xx = yy.clamp(0, H - 1), xx.clamp(0, W - 1)
        fy, fx = yy + ext, xx + ext
        flat = v.reshape(3, -1)
        if He * We == (H + 2 * ext) * (W + 2 * ext):
            cols = torch.empty(N, k, 3, dtype=v.dtype)
            idx = (fy * We + fx).reshape(-1).long()
            for c in range(3):
                cols[:, :, c] = torch.gather(flat[c], 0, idx).reshape(N, k)
        else:
            # compact level: rebuild _up2's phase-0 interpolation from the half-size array
            fy_i, fx_i = fy.long(), fx.long()
            iy0 = (fy_i >> 1).clamp(max=He - 1)
            ix0 = (fx_i >> 1).clamp(max=We - 1)
            iy1 = (iy0 + 1).clamp(max=He - 1)
            ix1 = (ix0 + 1).clamp(max=We - 1)
            wy = (fy_i & 1).to(v.dtype) * 0.5
            wx = (fx_i & 1).to(v.dtype) * 0.5
            cols = torch.empty(N, k, 3, dtype=v.dtype)
            for c in range(3):
                g = flat[c]
                a = g[iy0 * We + ix0]
                b = g[iy0 * We + ix1]
                cc = g[iy1 * We + ix0]
                dd = g[iy1 * We + ix1]
                # _up2 blends rows first and columns second; the order decides the last bit
                left = torch.where(wy > 0, 0.5 * (a + cc), a)
                right = torch.where(wy > 0, 0.5 * (b + dd), b)
                cols[:, :, c] = torch.where(wx > 0, 0.5 * (left + right), left)
        parts.append(cols.reshape(N, k * 3))
    return torch.cat(parts, 1)


def sampled_field(pyr, H, W, mode, stride, hint=0.5):
    """The 672 input numbers at every `stride`-th pixel.

    These numbers are raw colour samples in a neighbourhood, not a compressed feature, so this is
    simply the model's input evaluated at a reduced set of pixels.  Positions sit at coordinate
    k*stride taken modulo H/W (circular) or clamped (replicate), so the sampling wraps with the image
    instead of assuming a size divisible by the stride - a 688x567 texture is not divisible by 2.
    Returns [ny, nx, 672].
    """
    ny = (H + stride - 1) // stride + 1
    nx = (W + stride - 1) // stride + 1
    ys = torch.arange(ny) * stride
    xs = torch.arange(nx) * stride
    gy, gx = torch.meshgrid(ys, xs, indexing="ij")
    gy, gx = gy.reshape(-1), gx.reshape(-1)
    d = sample_exact(pyr, gy, gx, H, W, mode, torch.full((len(gy),), float(hint)))
    return d.reshape(ny, nx, -1), (ny, nx)


def blend_sampled(field, ys, xs, H, W, mode, stride):
    """Bilinear blend of a field sampled every `stride`-th pixel, at arbitrary pixel coordinates.

    The fractional weight is the physical distance to the next sample divided by the stride, so the
    blend is anchored to where the samples actually are and handles wrapping by itself.
    """
    ny, nx = field.shape[0], field.shape[1]
    ky = torch.div(ys, stride, rounding_mode="floor")
    kx = torch.div(xs, stride, rounding_mode="floor")
    fy = (ys - ky * stride).to(field.dtype) / stride
    fx = (xs - kx * stride).to(field.dtype) / stride
    ky1 = (ky + 1).clamp(max=ny - 1)
    kx1 = (kx + 1).clamp(max=nx - 1)
    a = field[ky, kx]
    b = field[ky, kx1]
    c = field[ky1, kx]
    d = field[ky1, kx1]
    fx = fx[:, None]
    fy = fy[:, None]
    top = a + (b - a) * fx
    bot = c + (d - c) * fx
    return top + (bot - top) * fy


def upscale_map(y, H, W):
    """[ny, nx, C] -> [C, H, W] bilinear, for a prediction made at a reduced rate."""
    t = y.permute(2, 0, 1)[None].float()
    return torch.nn.functional.interpolate(
        t, size=(H, W), mode="bilinear", align_corners=True
    )[0]


def _level_bases():
    bases, b = [], 0
    for n in GRIDS:
        bases.append(b)
        b += n * n
    return bases


BASES = _level_bases()
# slot (within the 223 triples) of the (0,0) offset of each level
ZERO_SLOT = []
for _b, _n, (_dy, _dx) in zip(BASES, GRIDS, OFFSETS):
    _k = int(np.flatnonzero((_dy == 0) & (_dx == 0))[0])
    ZERO_SLOT.append(_b + _k)
N_COLOUR = 3 * len(GRIDS)  # saturation, r-b, g-b per level


def colour_feats(desc):
    """(N, 672) descriptor -> (N, 27) chroma features, from the centre sample of each octave.

    Metalness is largely "warm/saturated metal" versus "neutral non-metal", and in raw RGB that
    is a quadratic decision.  Saturation and the two colour differences make it linear, which is
    what the rendered failures need: a brass atlas called non-metal while its neutral black
    backing is called metal, and a brass cauldron inverted against a grey background.
    """
    if desc.shape[1] == DIM + N_COLOUR:
        return desc[:, DIM:]
    rgb = desc[:, 3:].reshape(desc.shape[0], 223, 3)
    out = []
    for s in ZERO_SLOT:
        c = rgb[:, s, :]
        r, g, b = c[:, 0], c[:, 1], c[:, 2]
        out.append(torch.stack([c.amax(1) - c.amin(1), r - b, g - b], 1))
    return torch.cat(out, 1)

N_TEXTURE = 27  # per-octave MAD per channel, scaled


def texture_feats_rgb(rgb, scale=2.0):
    """(N, 223, 3) sampled colour grid -> (N, 27) per-octave MAD, per channel."""
    out = []
    for base, n in zip(BASES, GRIDS):
        v = rgb[:, base : base + n * n, :]
        out.append((v - v.mean(1, keepdim=True)).abs().mean(1))
    return torch.cat(out, 1) * scale


def texture_feats(desc, scale=2.0):
    """(N, 672) descriptor -> (N, 27) per-octave mean absolute deviation, per channel.

    The label statistics say this is the cue that separates metal from non-metal: correlation with
    "has metal" is -0.204, metal materials average 0.0141 fine energy against 0.0217, and every
    false-metal offender sits above every real metal material.  The descriptor contains the samples,
    but a deviation is not a linear function of them, so the first layer has to discover it and in
    24 k steps evidently does not.
    """
    return texture_feats_rgb(desc[:, 3:].reshape(desc.shape[0], 223, 3), scale)


def permutations():
    """Index arrays over the 669 RGB slots for the 8 dihedral transforms.

    The two uncentred 4x4 grids (offsets -1,0,1,2) are not closed under reflection, so they
    are left unpermuted: the augmentation is exact for 573/669 slots (85.7% of the
    descriptor) and is the identity on the remaining 96.  Documented deviation.
    """
    perms = []
    for t in range(8):
        order = []
        base = 0
        ok = True
        for n, (dy, dx) in zip(GRIDS, OFFSETS):
            pts = list(zip(dy.tolist(), dx.tolist()))
            if n == 4:
                order.extend(range(base, base + len(pts)))
                base += len(pts)
                continue
            index = {p: i for i, p in enumerate(pts)}
            for (y, x) in pts:
                if t & 1:
                    y, x = x, -y
                if t & 2:
                    y, x = -y, x
                if t & 4:
                    y, x = -x, y
                j = index.get((y, x))
                if j is None:
                    ok = False
                    j = 0
                order.append(base + j)
            base += len(pts)
        if ok:
            perms.append((t, np.array(order, dtype=np.int64)))
    return perms


def metal_hint(metal_u8: np.ndarray) -> float:
    m = float(metal_u8.astype(np.float32).mean() / 255.0)
    if m < 0.02:
        return 0.0
    if m > 0.10:
        return 1.0
    return (m - 0.02) / 0.08




