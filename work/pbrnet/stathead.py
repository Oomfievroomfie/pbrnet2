"""The 32x32 -> 9 statistics submodel, as its own module so it can be trained offline and frozen.

It predicts, per material, the mean / std / mean-absolute-deviation of each of the three output maps
from a 32x32 thumbnail of the albedo.  Trained offline against the true per-material statistics and
then frozen, it acts as a per-material prior on what the converter's output should look like: a
material whose predicted metalness std and MAD are zero cannot justify large metal regions.
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class StatHead(nn.Module):
    """thumb [B,3,32,32] -> [B,9] (mean, std, MAD for each of roughness/AO/metalness)."""

    def __init__(self, hid=12, out_dim=9):
        super().__init__()
        self.c = nn.ModuleList(
            [
                nn.Conv2d(3, hid, 3, stride=2, padding=1, bias=False),
                nn.Conv2d(hid, hid + 4, 3, stride=2, padding=1, bias=False),
                nn.Conv2d(hid + 4, 24, 3, stride=2, padding=1, bias=False),
            ]
        )
        self.b = nn.ModuleList(
            [nn.BatchNorm2d(hid), nn.BatchNorm2d(hid + 4), nn.BatchNorm2d(24)]
        )
        self.out = nn.Linear(4 * 4 * 24, out_dim)

    def forward(self, thumb):
        h = thumb
        for c, b in zip(self.c, self.b):
            h = F.relu(b(c(h)), inplace=True)
        return self.out(h.flatten(1))


def thumb32(entry_thumbs):
    """(64,64,3) float32 thumbnails -> [B,3,32,32] exactly as the trainer feeds it."""
    t = torch.from_numpy(entry_thumbs).float()
    if t.ndim == 3:
        t = t[None]
    return F.adaptive_avg_pool2d(t.permute(0, 3, 1, 2), 32)
