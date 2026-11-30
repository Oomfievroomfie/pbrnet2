"""Predict with a *given* whole-image statistics vector, the way training and the evaluator do.

`INF.full_map` recomputes the 54 statistics from whatever image it is handed. On a crop that is not the
material's fingerprint any more, so the gate - whose entire input is those 54 numbers - is being asked a
different question than it was trained on. Anything measured on crops has to pass the whole image's
statistics in explicitly, which is what this does.
"""
import numpy as np
import torch

from pbrnet import descriptor as D


@torch.no_grad()
def predict_with_stats(model, img, stats, hint=0.5, mode="circular", rows=64):
    """img [3,h,w] in [0,1], stats [1,54] the whole-image statistics -> [3,h,w]."""
    model.eval()
    h, w = img.shape[-2:]
    pyr = D.build_pyramid(D.extend_img(img[None], mode), mode)
    colour = bool(getattr(model, "needs_colour", False))
    out = torch.zeros(3, h, w)
    for y0 in range(0, h, rows):
        y1 = min(h, y0 + rows)
        ys = torch.arange(y0, y1).repeat_interleave(w)
        xs = torch.arange(0, w).repeat(y1 - y0)
        d = D.sample_exact(pyr, ys, xs, h, w, mode, torch.full((len(ys),), float(hint)))
        if colour:
            d = torch.cat([d, D.colour_feats(d)], 1)
        d = torch.cat([d, stats.expand(len(ys), -1)], 1)
        out[:, y0:y1] = model.predict(d).reshape(y1 - y0, w, 3).permute(2, 0, 1)
    return out


@torch.no_grad()
def gate_with_stats(model, img, stats, hint=0.5, mode="circular"):
    """The image-level gate this model would apply, from the statistics it is actually given."""
    model.eval()
    h, w = img.shape[-2:]
    pyr = D.build_pyramid(D.extend_img(img[None], mode), mode)
    d = D.sample_exact(pyr, torch.tensor([0]), torch.tensor([0]), h, w, mode,
                       torch.tensor([float(hint)]))
    d = torch.cat([d, D.colour_feats(d)], 1)
    x = torch.cat([d, stats], 1)
    return float(model.gate(x)[0, 0])
