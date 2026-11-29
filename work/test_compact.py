"""Does the compact pyramid give bit-identical numbers, and what does it save?"""
import sys

import torch

sys.path.insert(0, ".")
from pbrnet import descriptor as D

torch.set_num_threads(6)
print("sample_exact: compact levels vs full-size levels")
bad = 0
for (H, W) in ((1024, 1024), (567, 688), (97, 103), (33, 64), (8, 8), (2, 3)):
    for mode in ("circular", "replicate"):
        img = torch.rand(1, 3, H, W)
        full = D.build_pyramid(D.extend_img(img, mode), mode)
        comp = D.build_pyramid(D.extend_img(img, mode), mode, compact=True)
        sizes = [lv.shape[-2:] for lv in comp]
        for rows in (1, min(16, H), H):
            N = rows * W
            ys = torch.arange(0, rows).repeat_interleave(W)
            xs = torch.arange(0, W).repeat(rows)
            hint = torch.rand(N)
            a = D.sample_exact(full, ys, xs, H, W, mode, hint)
            b = D.sample_exact(comp, ys, xs, H, W, mode, hint)
            ok = torch.equal(a, b)
            bad += 0 if ok else 1
            if not ok:
                print(f"  MISMATCH {H}x{W} {mode} rows {rows}: max |diff| {float((a - b).abs().max()):.3e}")
        if (H, W) == (1024, 1024) and mode == "circular":
            mf = sum(lv.numel() * lv.element_size() for lv in full) / 1e6
            mc = sum(lv.numel() * lv.element_size() for lv in comp) / 1e6
            print(f"  1024x1024: full {mf:.0f} MB -> compact {mc:.0f} MB, level shapes {sizes[:3]}...")
print("mismatches:", bad)
