"""Store the pyramid's half-size arrays instead of eight full-size copies.

Every level is `_up2` of a half-size array: out[2i] = d[i], out[2i+1] = (d[i] + d[i+1]) / 2. Storing
d and interpolating at sample time therefore gives the same numbers at 1/4 the memory per level.
"""
from pathlib import Path

W = Path(__file__).parent
p = W / "pbrnet" / "descriptor.py"
s = p.read_text()

old = '''def build_pyramid(img: torch.Tensor, mode: str = "circular") -> list[torch.Tensor]:
    """img: [1,3,H,W] float. Returns 9 levels, each [1,3,H,W] blurred-and-reupsampled.

    `mode` selects the domain rule ('circular' or 'replicate'); with 'circular' every level is
    an exact function of the periodic extension of the image, so a wrapping result has no
    boundary phase error.
    """
    levels = [img]
    cur = img
    H, W = img.shape[-2:]
    for _ in range(1, 9):
        d = _down2(cur, mode)
        cur = _up2(d, (H, W), mode)
        levels.append(cur)
    return levels'''
new = '''def build_pyramid(img: torch.Tensor, mode: str = "circular", compact: bool = False) -> list:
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
    return levels'''
assert s.count(old) == 1
s = s.replace(old, new)

old = '''    for lv, (dy, dx) in zip(pyr, OFFSETS):
        v = lv[0]
        He, We = v.shape[-2], v.shape[-1]
        k = len(dy)
        yy = ys[:, None] + torch.as_tensor(dy)[None, :]
        xx = xs[:, None] + torch.as_tensor(dx)[None, :]
        if mode == "circular":
            yy, xx = yy % H, xx % W
        else:
            yy, xx = yy.clamp(0, H - 1), xx.clamp(0, W - 1)
        idx = ((yy + ext) * We + (xx + ext)).reshape(-1).long()
        cols = torch.empty(N, k, 3, dtype=v.dtype)
        flat = v.reshape(3, -1)
        for c in range(3):
            cols[:, :, c] = torch.gather(flat[c], 0, idx).reshape(N, k)
        parts.append(cols.reshape(N, k * 3))
    return torch.cat(parts, 1)'''
new = '''    for lv, (dy, dx) in zip(pyr, OFFSETS):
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
            iy0 = (fy >> 1).clamp(max=He - 1)
            ix0 = (fx >> 1).clamp(max=We - 1)
            iy1 = (iy0 + 1).clamp(max=He - 1)
            ix1 = (ix0 + 1).clamp(max=We - 1)
            wy = (fy & 1).to(v.dtype) * 0.5
            wx = (fx & 1).to(v.dtype) * 0.5
            cols = torch.empty(N, k, 3, dtype=v.dtype)
            for c in range(3):
                g = flat[c]
                a = g[iy0 * We + ix0]
                b = g[iy0 * We + ix1]
                cc = g[iy1 * We + ix0]
                dd = g[iy1 * We + ix1]
                top = a + (b - a) * wx
                bot = cc + (dd - cc) * wx
                cols[:, :, c] = top + (bot - top) * wy
        parts.append(cols.reshape(N, k * 3))
    return torch.cat(parts, 1)'''
assert s.count(old) == 1
s = s.replace(old, new)
p.write_text(s)
print("compact pyramid + exact reconstruction added")

# inference uses the compact form
p = W / "pbrnet" / "infer.py"
s = p.read_text()
n = s.count('D.build_pyramid(D.extend_img(img[None], mode), mode)')
s = s.replace('D.build_pyramid(D.extend_img(img[None], mode), mode)',
              'D.build_pyramid(D.extend_img(img[None], mode), mode, compact=True)')
p.write_text(s)
print(f"infer.py builds the compact pyramid in {n} places")
