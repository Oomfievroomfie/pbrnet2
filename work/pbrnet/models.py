"""Candidate architectures.

Every model exposes:
    forward(x)          -> tensor [B,3,H,W] in the space the loss consumes
    predict(x)          -> [B,3,H,W] clamped to [0,1] (the shipped output)
    pad_mode            -> 'circular' | 'replicate'
    radius              -> int, >= half the receptive field
    gpool               -> int, extra average-pool applied before the global view (train aug)
"""
from __future__ import annotations

import numpy as np
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

from .stathead import StatHead


def padxy(x, p, mode):
    if p == 0:
        return x
    return F.pad(x, (p, p, p, p), mode=mode)


class ConvB(nn.Module):
    """k x k conv with explicit boundary padding + BatchNorm (+ ReLU).

    `stride` defaults to 1, which is what every pre-existing model uses.  With k=3 and padding 1 a
    stride of 2 halves an even input exactly, so it is the downsampler of the block U-Net below.
    """

    def __init__(self, cin, cout, k=3, act=True, stride=1):
        super().__init__()
        self.p = k // 2
        self.conv = nn.Conv2d(cin, cout, k, stride=stride, bias=False)
        self.bn = nn.BatchNorm2d(cout)
        self.act = act

    def forward(self, x, mode):
        y = self.conv(padxy(x, self.p, mode))
        y = self.bn(y)
        return F.relu(y, inplace=True) if self.act else y


class Seq(nn.Module):
    """Sequential that threads the boundary mode through its children."""

    def __init__(self, *mods):
        super().__init__()
        self.mods = nn.ModuleList(mods)

    def forward(self, x, mode):
        for m in self.mods:
            x = m(x, mode)
        return x


class Res(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.c1 = ConvB(c, c)
        self.c2 = ConvB(c, c, act=False)

    def forward(self, x, mode):
        return F.relu(x + self.c2(self.c1(x, mode), mode), inplace=True)


def downsample(x, mode):
    dh, dw = x.shape[-2] % 2, x.shape[-1] % 2
    if dh or dw:
        x = F.pad(x, (0, dw, 0, dh), mode=mode)
    return F.avg_pool2d(x, 2)


THUMB = 64


class GlobalView(nn.Module):
    """Small CNN over the whole-texture thumbnail (THUMB x THUMB).

    The thumbnail is a fixed-scale average-pooled view of the *entire* texture, so the same
    statistics are seen at train time (per training image) and at inference time (the whole
    input), independent of resolution and of tiling.  Output: a per-image context vector.
    """

    def __init__(self, out_dim, hid=16):
        super().__init__()
        self.c = nn.ModuleList(
            [
                nn.Conv2d(3, hid, 3, stride=2, padding=1, bias=False),
                nn.Conv2d(hid, hid * 2, 3, stride=2, padding=1, bias=False),
                nn.Conv2d(hid * 2, hid * 2, 3, stride=2, padding=1, bias=False),
            ]
        )
        self.b = nn.ModuleList(
            [nn.BatchNorm2d(hid), nn.BatchNorm2d(hid * 2), nn.BatchNorm2d(hid * 2)]
        )
        self.out = nn.Linear(hid * 4 + 6, out_dim)

    def forward(self, thumb):
        h = thumb
        for c, b in zip(self.c, self.b):
            h = F.relu(b(c(h)), inplace=True)
        g = torch.cat([h.mean((2, 3)), h.amax((2, 3)), thumb.mean((2, 3)), thumb.std((2, 3), unbiased=False)], 1)
        return self.out(g)


class Base(nn.Module):
    pad_mode = "circular"
    radius = 0
    has_global = False

    @property
    def n_params(self):
        return sum(p.numel() for p in self.parameters())

    def predict(self, x, thumb=None):
        return self.forward(x, thumb).clamp(0.0, 1.0)

    def _gvec(self, x, thumb=None):
        g = getattr(self, "_global", None)
        if g is not None:
            return g
        if thumb is None:
            thumb = F.adaptive_avg_pool2d(x, THUMB)
        g = self.gview(thumb)
        if getattr(self, "gh", None) is not None:
            g = self.gh(g)
        return g

    def set_global(self, g):
        self._global = g


# --------------------------------------------------------------------------- baseline
class DescriptorMLP(nn.Module):
    """Reference model: fixed 672-d multi-octave descriptor + 5-layer MLP."""

    radius = 280
    in_dim = 672
    pad_mode = "circular"
    has_global = False
    gpool = 1
    descriptor_model = True
    use_hint = True
    affine_head = True
    out_gain = False

    def __init__(self, hidden=(192, 128, 64, 16)):
        super().__init__()
        dims = [self.in_dim, *hidden]
        layers = []
        for a, b in zip(dims[:-1], dims[1:]):
            layers += [nn.Linear(a, b), nn.LeakyReLU(0.1)]
        self.trunk = nn.Sequential(*layers)
        self.out = nn.Linear(hidden[-1], 3)
        if self.affine_head:
            self.affine = nn.Linear(3, 3)
            nn.init.eye_(self.affine.weight)
            nn.init.zeros_(self.affine.bias)
        else:
            self.affine = None
        if self.out_gain:
            # one gain and one bias per output channel, on the logits: 3x1, not 3x3
            self.logit_gain = nn.Parameter(torch.ones(3))
            self.logit_bias = nn.Parameter(torch.zeros(3))

    out_act = "sigmoid"

    def head(self, pre):
        """Logit -> output.

        `sigmoid` is the reference's head; `linear` predicts the value directly, which can emit
        exactly 0 or exactly 1 and keeps the MSE gradient of magnitude 2(pred - target) at those
        targets instead of damping it by sigmoid'(logit). The [0, 1] range is enforced at inference
        by `predict`, not inside the loss.
        """
        if getattr(self, "logit_gain", None) is not None:
            pre = pre * self.logit_gain + self.logit_bias
        if self.out_act == "sigmoid":
            return torch.sigmoid(pre)
        if self.out_act == "scaled":
            return 1.2 * torch.sigmoid(pre) - 0.1
        if self.out_act == "linear_clamped":
            # the metric clamps to [0, 1], so the loss should too: an overshoot past 1 costs nothing
            # in the metric, and penalising it only teaches the model to hedge below 1
            return pre.clamp(0.0, 1.0)
        # "linear" falls through to here: no squashing at all, the loss sees the raw value and only
        # inference clamps. Reached by any unrecognised out_act, exactly as before this option existed.
        return pre

    @property
    def n_params(self):
        return sum(p.numel() for p in self.parameters())

    def forward(self, x, thumb=None):
        if not self.use_hint:
            x = x.clone()
            x[:, :3] = 0.5
        p = self.head(self.out(self.trunk(x)))
        return self.affine(p) if self.affine is not None else p

    def predict(self, x, thumb=None):
        return self.forward(x, thumb).clamp(0.0, 1.0)


class DescrNet(DescriptorMLP):
    """Same fixed descriptor, with the assessed hint and bottleneck weaknesses removed.

    * metallicity hint removed (slots 0-2 pinned to the neutral 0.5);
    * 16-unit bottleneck widened to 64 (the descriptor is unchanged, so the comparison is
      about capacity and head design, not representation);
    * the post-sigmoid 3x3 affine map is gone.  That map was the only thing that could push a
      value outside [0, 1] (hence the reference's inference clamp); removing it therefore makes
      the clamp a no-op rather than being an improvement.  A sigmoid cannot emit 0 or 1 exactly,
      but in float32 it saturates to them, and 0 and 1 are legitimate targets - measured: the
      shipped model emits exactly 0 for 3.1 % of metalness pixels and > 0.999 for 2.1 % of AO
      pixels, so the head is not what limits the extremes.  No measured gain is attributed to
      this removal: it shipped in the same run as the hint removal and the widening.
    """

    use_hint = False
    affine_head = False

    def __init__(self, hidden=(192, 128, 64, 64)):
        super().__init__(hidden)


class BaselineNoHint(DescriptorMLP):
    """Reference architecture with only the metallicity hint removed."""

    use_hint = False


class BaselineWide(DescriptorMLP):
    """Reference architecture with only the 16-unit bottleneck widened to 64."""

    def __init__(self, hidden=(192, 128, 64, 64)):
        super().__init__(hidden)


class BaseNoHintNoAffine(DescriptorMLP):
    """Reference architecture with the hint and the post-sigmoid affine removed, bottleneck 16.

    This is the combination that leaves out the bottleneck widening, which costs about 5 % on its
    own (section 8.12).
    """

    use_hint = False
    affine_head = False


class BaselineNoAffine(DescriptorMLP):
    """Reference architecture with only the post-sigmoid 3x3 affine removed."""

    affine_head = False


class DescrNetGain(DescrNet):
    """descrnet plus the per-channel logit gain (3x1 before the sigmoid)."""

    out_gain = True


class DescrNetColour(DescrNet):
    """DescrNet plus 27 explicit chroma features (per-octave saturation, r-b, g-b).

    The rendered failures are warm-metal-versus-neutral-surface confusions, which in raw RGB is a
    quadratic decision for the first layer to learn.  This makes the cue linear.  Same parameter
    bracket: 699 -> 192 in the first layer instead of 672 -> 192.
    """

    needs_colour = True

    def __init__(self, hidden=(192, 128, 64, 64)):
        self.in_dim = 672 + 27
        super().__init__(hidden)


class DescrGateNet(DescrNetColour):
    """Descrcolour with the metalness channel gated by a per-material scalar.

    Input layout is [descriptor+chroma (699), per-material octave stats (54)]; the trunk sees the
    first 699, the gate sees the last 54.  The gate starts near 0.9 so the metalness field is
    essentially unchanged at initialisation.
    """

    needs_colour = True
    needs_stats = True
    gate_dim = 54
    trunk_dim = 699

    def __init__(self, hidden=(192, 128, 64, 64)):
        super().__init__(hidden)
        self.g1 = nn.Linear(self.gate_dim, 32)
        self.g2 = nn.Linear(32, 1)
        nn.init.zeros_(self.g2.weight)
        nn.init.constant_(self.g2.bias, 2.0)

    def gate(self, x):
        return torch.sigmoid(self.g2(torch.relu(self.g1(x[:, self.trunk_dim :]))))

    def forward(self, x, thumb=None):
        base = super().forward(x[:, : self.trunk_dim], thumb)
        s = self.gate(x) if x.shape[1] > self.trunk_dim else torch.ones(base.shape[0], 1)
        return torch.cat([base[:, :2], base[:, 2:3] * s], 1)


class DescrStatNet(DescrNetColour):
    """Descrcolour + 9 predicted per-material output statistics (mean, std, MAD per map).

    Input layout is [descriptor+chroma (699), predicted stats (9)].  `stat_dropout` replaces the
    predicted statistics with the dataset-mean prior for that fraction of samples, so the trunk
    cannot depend on them; that is the guard against memorising per-material statistics.
    """

    needs_colour = True
    stat_dim = 9
    trunk_dim = 699
    stat_dropout = 0.0

    def __init__(self, hidden=(192, 128, 64, 64), hid=12):
        super().__init__(hidden)
        # the first layer really consumes the 9 statistics: widen its input
        first = self.trunk[0]
        self.trunk[0] = nn.Linear(self.in_dim + self.stat_dim, first.out_features)
        self.in_dim = self.in_dim + self.stat_dim
        self.stathead = StatHead(hid=hid, out_dim=self.stat_dim)
        self.register_buffer("stat_prior", torch.zeros(1, self.stat_dim))

    def stats(self, thumb):
        """thumb: [B,3,32,32] -> [B,9] predicted (mean, std, MAD) per output map."""
        return self.stathead(thumb)

    def forward(self, x, thumb=None):
        return super().forward(x, thumb)


class DescrGateStat(DescrNetColour):
    """Chroma features + statistics head + image-level metalness gate in one model.

    Input layout (matching the trainer and the evaluator): descriptor+chroma (699), per-material
    octave statistics for the gate (54), predicted output statistics (9) = 762.  The trunk reads
    the 699 and the 9; the gate reads the 54.
    """

    needs_colour = True
    needs_stats = True
    stat_dim = 9
    stat_dropout = 0.0
    gate_dim = 54
    chroma_end = 699
    pre_end = 753

    def __init__(self, hidden=(192, 128, 64, 64), hid=12):
        super().__init__(hidden)
        self.stathead = StatHead(hid=hid, out_dim=self.stat_dim)
        self.register_buffer("stat_prior", torch.zeros(1, self.stat_dim))
        first = self.trunk[0]
        self.trunk[0] = nn.Linear(self.in_dim + self.stat_dim, first.out_features)
        self.in_dim = self.in_dim + self.stat_dim
        self.g1 = nn.Linear(self.gate_dim, 32)
        self.g2 = nn.Linear(32, 1)
        nn.init.zeros_(self.g2.weight)
        nn.init.constant_(self.g2.bias, 2.0)

    def stats(self, thumb):
        return self.stathead(thumb)

    def gate(self, x):
        return torch.sigmoid(self.g2(torch.relu(self.g1(x[:, self.chroma_end : self.pre_end]))))

    def forward(self, x, thumb=None):
        pieces = torch.cat([x[:, : self.chroma_end], x[:, self.pre_end :]], 1)
        base = super().forward(pieces, thumb)
        s = self.gate(x) if x.shape[1] >= self.pre_end else torch.ones(base.shape[0], 1)
        return torch.cat([base[:, :2], base[:, 2:3] * s], 1)


class DescrTexGateNet(DescrGateNet):
    """Descrgate plus 27 explicit per-octave fine-texture (MAD) features.

    Input layout: descriptor+chroma (699), texture MADs (27), per-material stats (54) = 780.
    The trunk reads the first 726, the gate the last 54.
    """

    needs_colour = True
    needs_stats = True
    needs_texture = True
    gate_dim = 54
    trunk_dim = 726

    def __init__(self, hidden=(192, 128, 64, 64)):
        super().__init__(hidden)
        first = self.trunk[0]
        self.trunk[0] = nn.Linear(self.trunk_dim, first.out_features)
        self.in_dim = self.trunk_dim

    def forward(self, x, thumb=None):
        base = DescrNetColour.forward(self, x[:, : self.trunk_dim], thumb)
        if x.shape[1] <= self.trunk_dim:
            return base
        s = torch.sigmoid(self.g2(torch.relu(self.g1(x[:, self.trunk_dim :]))))
        return torch.cat([base[:, :2], base[:, 2:3] * s], 1)


class DescrConvNet(DescrNet):
    """Descrcolour plus a learned 3x3 conv stack over the finest 9x9 sampled grid."""

    needs_colour = True
    hid = 12
    n_feat = 4 * hid
    in_dim = 672 + 27 + n_feat

    def __init__(self, hidden=(192, 128, 64, 64), hid=12):
        super().__init__(hidden)
        self.hid = hid
        self.c1 = nn.Conv2d(3, hid, 3, padding=0, bias=False)
        self.b1 = nn.BatchNorm2d(hid)
        self.c2 = nn.Conv2d(hid, hid, 3, padding=0, bias=False)
        self.b2 = nn.BatchNorm2d(hid)

    def _local(self, desc):
        g = desc[:, 3 : 3 + 243].reshape(-1, 81, 3).permute(0, 2, 1).reshape(-1, 3, 9, 9)
        h1 = F.relu(self.b1(self.c1(g)), inplace=True)          # 9x9 -> 7x7
        c1 = h1[:, :, 3, 3]
        if self.b2.training:
            # Training BatchNorm uses all 25 spatial positions.
            c2 = F.relu(self.b2(self.c2(h1)), inplace=True)[:, :, 2, 2]
        else:
            center = h1[:, :, 2:5, 2:5].reshape(len(h1), -1)
            c2 = F.linear(center, self.c2.weight.flatten(1))
            c2 = F.relu(self.b2(c2[:, :, None, None]), inplace=True)[:, :, 0, 0]
        tex = (h1 - c1[:, :, None, None]).abs().mean((2, 3))
        gavg = h1.mean((2, 3))
        return torch.cat([c1, c2, tex, gavg], 1)

    def forward(self, x, thumb=None):
        if not hasattr(self, "c1"):
            return super().forward(x, thumb)
        desc, chroma = x[:, :672].clone(), x[:, 672:699]
        desc[:, :3] = 0.5  # hint pinned to neutral 0.5, same as the parent model
        z = torch.cat([desc, chroma, self._local(desc)], 1)
        return self.head(self.out(self.trunk(z)))


class DescrConvGateNet(DescrConvNet):
    """Learned local operator over the 9x9 sampled grid, plus the image-level metalness gate.

    Input layout: descriptor + chroma (699), per-material octave statistics (54).  The trunk and the
    local operator read the first 699; the gate reads the last 54.
    """

    needs_stats = True
    gate_dim = 54

    def __init__(self, hidden=(192, 128, 64, 64), hid=12):
        super().__init__(hidden, hid)
        self.g1 = nn.Linear(self.gate_dim, 32)
        self.g2 = nn.Linear(32, 1)
        nn.init.zeros_(self.g2.weight)
        nn.init.constant_(self.g2.bias, 2.0)

    def gate(self, x):
        return torch.sigmoid(self.g2(torch.relu(self.g1(x[:, 699:]))))

    def forward(self, x, thumb=None):
        base = super().forward(x[:, :699], thumb)
        if x.shape[1] <= 699:
            return base
        return torch.cat([base[:, :2], base[:, 2:3] * self.gate(x)], 1)


class DescrConvGateStat(DescrConvGateNet):
    """The best design plus a frozen, pre-trained statistics head on the 32x32 thumbnail.

    Input layout: descriptor+chroma (699), per-material octave statistics (54, gate only),
    frozen-head statistics (9).  The trunk/local operator read 699 + 9; the gate reads 699:753.
    """

    stat_dim = 9
    stat_dropout = 0.0
    pre_end = 753

    def __init__(self, hidden=(192, 128, 64, 64), hid=12):
        super().__init__(hidden, hid)
        self.stathead = StatHead(hid=hid, out_dim=self.stat_dim)
        self.register_buffer("stat_prior", torch.zeros(1, self.stat_dim))
        first = self.trunk[0]
        self.trunk[0] = nn.Linear(self.in_dim + self.stat_dim, first.out_features)
        self.in_dim = self.in_dim + self.stat_dim

    def stats(self, thumb):
        return self.stathead(thumb)

    def gate(self, x):
        return torch.sigmoid(self.g2(torch.relu(self.g1(x[:, 699 : self.pre_end]))))

    def forward(self, x, thumb=None):
        if x.shape[1] <= self.pre_end:
            return super().forward(x, thumb)
        desc, chroma = x[:, :672].clone(), x[:, 672:699]
        desc[:, :3] = 0.5
        z = torch.cat([desc, chroma, self._local(desc), x[:, self.pre_end :]], 1)
        base = self.head(self.out(self.trunk(z)))
        return torch.cat([base[:, :2], base[:, 2:3] * self.gate(x)], 1)


class DescrConvGateStatClass(DescrConvGateNet):
    """Best design where the frozen-head statistics feed the *image-level gate*, not the per-pixel
    features.

    A per-material scalar cannot say where the metal is, so as a per-pixel input it only moves the
    whole map's level (measured: metalness holdout MSE +34%).  The gate is an image-level decision
    -- "does this texture use metalness at all" -- which is exactly what the statistic describes.
    Input layout: descriptor+chroma (699), per-material octave statistics (54), frozen-head (9).
    The trunk reads the first 699; the gate reads all 63 image-level numbers.
    """

    stat_dim = 9
    stat_dropout = 0.0
    pre_end = 753

    def __init__(self, hidden=(192, 128, 64, 64), hid=12):
        super().__init__(hidden, hid)
        self.stathead = StatHead(hid=hid, out_dim=self.stat_dim)
        self.register_buffer("stat_prior", torch.zeros(1, self.stat_dim))
        self.g1 = nn.Linear(self.gate_dim + self.stat_dim, 32)
        self.g2 = nn.Linear(32, 1)
        nn.init.zeros_(self.g2.weight)
        nn.init.constant_(self.g2.bias, 2.0)

    def stats(self, thumb):
        return self.stathead(thumb)

    def gate(self, x):
        return torch.sigmoid(self.g2(torch.relu(self.g1(x[:, 699:]))))

    def forward(self, x, thumb=None):
        if x.shape[1] <= self.pre_end:
            return super().forward(x, thumb)
        base = DescrConvNet.forward(self, x[:, :699], thumb)
        return torch.cat([base[:, :2], base[:, 2:3] * self.gate(x)], 1)


STAT_BUFFER_NAMES = ("mu", "sd", "zmu", "w0", "b0", "w1", "b1", "w2", "b2")


def _load_stat_buffers(model, filename, head_state):
    if head_state is None:
        path = Path(__file__).resolve().parents[2] / "data" / filename
        with np.load(path) as saved:
            head_state = {f"sh_{key}": torch.from_numpy(saved[key]) for key in STAT_BUFFER_NAMES}
    for key in STAT_BUFFER_NAMES:
        name = f"sh_{key}"
        model.register_buffer(name, head_state[name].detach().float().clone())


def thumbnail_prior(g, mu, sd, zmu, w0, b0, w1, b1, w2, b2):
    z = (g - mu) / sd
    z = torch.tanh(z @ w0.T + b0)
    z = torch.tanh(z @ w1.T + b1)
    z = z @ w2.T + b2 + zmu
    return torch.cat([torch.sigmoid(z[:, :3]), torch.exp(z[:, 3:]).clamp(1e-4, 0.5)], 1)


class DescrConvGateStat9(DescrConvGateNet):
    """Nine output statistics computed from the image statistics by a small smooth head.

    The memorised head of 8.10 is a convolutional network over a 32x32 thumbnail with 9 077 parameters
    for 384 materials, i.e. enough to key on identity. This replaces it with 2 441 parameters mapping
    the 54 whole-texture statistics - which the model already receives - to the same nine numbers
    ([rough, AO, metal] x [mean, std, MAD]), with transformed targets and weight decay. It cannot be a
    per-material table: 2 441 parameters cannot store 384 rows of nine, and every input is already an
    aggregate of the image.

    Layout matches DescrConvGateStatClass so the only difference from a memorised-head run is where
    the nine numbers come from: descriptor+chroma (699) + local (48) + the nine statistics in the
    trunk, and the gate reads the 54 statistics.
    """

    out_act = "scaled"
    stat_dim = 9
    pre_end = 753

    def __init__(self, hidden=(192, 128, 64, 64), hid=12, head_state=None):
        super().__init__(hidden, hid)
        _load_stat_buffers(self, "stathead9.npz", head_state)
        first = self.trunk[0]
        self.trunk[0] = nn.Linear(first.in_features + self.stat_dim, first.out_features)
        self.in_dim = self.in_dim + self.stat_dim
        self.g1 = nn.Linear(self.gate_dim, 32)
        self.g2 = nn.Linear(32, 1)
        nn.init.zeros_(self.g2.weight)
        nn.init.constant_(self.g2.bias, 2.0)

    def head9(self, g):
        """54 whole-texture statistics -> nine statistics in raw units."""
        z = (g - self.sh_mu) / self.sh_sd
        z = torch.tanh(z @ self.sh_w0.T + self.sh_b0)
        z = torch.tanh(z @ self.sh_w1.T + self.sh_b1)
        z = z @ self.sh_w2.T + self.sh_b2 + self.sh_zmu
        # inverse of the target transform: means through a logit, std/MAD through log
        mean_cols = torch.sigmoid(z[:, 0:3])
        std_cols = torch.exp(z[:, 3:9])
        return torch.cat([mean_cols, std_cols], 1)

    def gate(self, x):
        return torch.sigmoid(self.g2(torch.relu(self.g1(x[:, 699 : self.pre_end]))))

    def forward(self, x, thumb=None):
        if x.shape[1] < self.pre_end:
            raise RuntimeError("descrconvgate_stat9 needs the full 753-column layout "
                               "(descriptor+chroma+local, then the 54 whole-texture statistics)")
        g = x[:, 699 : self.pre_end]
        s9 = self.head9(g)
        desc, chroma = x[:, :672].clone(), x[:, 672:699]
        desc[:, :3] = 0.5
        z = torch.cat([desc, chroma, self._local(desc), s9], 1)
        base = self.head(self.out(self.trunk(z)))
        # kept for the auxiliary loss: the main loss only ever sees the product (section 8.18)
        self.last_base = base
        self.last_gate = self.gate(x)
        return torch.cat([base[:, :2], base[:, 2:3] * self.last_gate], 1)


class DescrConvGateStat9Hint(DescrConvGateStat9):
    """The shipped design with the metallicity hint restored as a control channel.

    The reference model's hint is the tool's manual override. Bulk work runs at 0.5
    (neutral, pixels decide); re-processing a known-wrong material sets 0 or 1 and the human's
    assertion should dominate, even when the pixels look otherwise ("it looks like fur, it is copper
    wire brush"; "it looks like steel, it is plastic"). The hint shifts how metallific the map is; the
    network still supplies the structure, so 1.0 does not mean "every pixel is metal".

    `DescrConvNet.forward` sets the hint slots to 0.5, which removes that control from the conv
    family entirely. Here the hint reaches both the trunk (through its own slots) and the gate, since
    the gate is the part that decides image-level metallicity and would otherwise ignore the human.
    """

    use_hint = True

    def __init__(self, hidden=(192, 128, 64, 64), hid=12, head_state=None):
        super().__init__(hidden, hid, head_state=head_state)
        self.g1 = nn.Linear(self.gate_dim + 1 + self.stat_dim, 32)
        nn.init.kaiming_uniform_(self.g1.weight, a=5 ** 0.5)
        nn.init.zeros_(self.g2.weight)
        nn.init.constant_(self.g2.bias, 2.0)

    def gate(self, x):
        g = x[:, 699 : self.pre_end]
        s9 = self.head9(g)
        hint = x[:, 0:1]
        return torch.sigmoid(self.g2(torch.relu(self.g1(torch.cat([g, hint, s9], 1)))))

    def forward(self, x, thumb=None):
        if x.shape[1] < self.pre_end:
            raise RuntimeError("descrconvgate_stat9hint needs the full 753-column layout")
        hint = x[:, 0:1]
        g = x[:, 699 : self.pre_end]
        s9 = self.head9(g)
        desc, chroma = x[:, :672].clone(), x[:, 672:699]
        desc[:, :3] = hint  # the hint is the control input, not something to erase
        z = torch.cat([desc, chroma, self._local(desc), s9], 1)
        base = self.head(self.out(self.trunk(z)))
        # kept for the auxiliary loss: the product is what the main loss sees, so without a term on
        # this the pre-gate metalness is only ever trained where it cannot be identified (section 8.18)
        self.last_base = base
        self.last_gate = self.gate(x)
        return torch.cat([base[:, :2], base[:, 2:3] * self.last_gate], 1)


class DescrConvGateStat9HintStats(DescrConvGateStat9Hint):
    """Section 8.18: give the *trunk* the same 54 statistics the gate reads.

    The gate closes on 299 of 384 materials and nothing sits between 0.1 and 0.9, so the metalness map
    is a per-material switch multiplying a field the loss never constrains where the gate is shut. With
    the statistics in the trunk, a closed gate can no longer hide an unidentifiable map: the trunk sees
    the same material fingerprint the gate does, so it can put the metalness level on the map itself and
    the gate becomes a redundant safety net rather than the only source of the value.

    Cost is 54 extra input columns (10 368 parameters), same hidden sizes, same training recipe.
    """

    stats_trunk = True

    def __init__(self, hidden=(192, 128, 64, 64), hid=12, head_state=None):
        super().__init__(hidden, hid, head_state=head_state)
        first = self.trunk[0]
        self.trunk[0] = nn.Linear(first.in_features + self.gate_dim, first.out_features)
        self.in_dim = self.in_dim + self.gate_dim

    def forward(self, x, thumb=None):
        if x.shape[1] < self.pre_end:
            raise RuntimeError("descrconvgate_stat9hint2st needs the full 753-column layout")
        hint = x[:, 0:1]
        g = x[:, 699 : self.pre_end]
        s9 = self.head9(g)
        desc, chroma = x[:, :672].clone(), x[:, 672:699]
        desc[:, :3] = hint
        z = torch.cat([desc, chroma, self._local(desc), s9, g], 1)
        base = self.head(self.out(self.trunk(z)))
        self.last_base = base
        self.last_gate = self.gate(x)
        return torch.cat([base[:, :2], base[:, 2:3] * self.last_gate], 1)


class DescrConvGateStat9HintStatsNoGate(DescrConvGateStat9HintStats):
    """Section 8.18 arm: statistics in the trunk, and the image-level gate no longer multiplies the map.

    If the metalness level lives in the map, nothing needs to decide it per material, so the loss sees
    the metalness channel directly at every pixel - no product that can hide an unidentified field. The
    gate is still computed and reported, it just does not scale the output.
    """

    no_gate = True

    def forward(self, x, thumb=None):
        if x.shape[1] < self.pre_end:
            raise RuntimeError("descrconvgate_stat9hint2stng needs the full 753-column layout")
        hint = x[:, 0:1]
        g = x[:, 699 : self.pre_end]
        s9 = self.head9(g)
        desc, chroma = x[:, :672].clone(), x[:, 672:699]
        desc[:, :3] = hint
        z = torch.cat([desc, chroma, self._local(desc), s9, g], 1)
        base = self.head(self.out(self.trunk(z)))
        self.last_base = base
        self.last_gate = self.gate(x)
        # at hint 0 or 1 the human still owns the image-level level, which is the one thing the gate was
        # doing; at 0.5 the map is the trunk's own opinion, unmodified
        t = (2.0 * hint - 1.0).abs().clamp(0.0, 1.0)
        level = (1.0 - t) * torch.ones_like(t) + t * hint
        return torch.cat([base[:, :2], base[:, 2:3] * level], 1)


class DescrConvGateStat9Hint2Stats(DescrConvGateStat9HintStats):
    """8.20 ship candidate: statistics in the trunk, and the human still owns the image-level level.

    `DescrConvGateStat9HintStats` inherits the *plain* learned gate, which lets the image overrule the
    hint (wood at hint 1 stayed at 0.038). This puts back the section 8.17 override on top of the wider
    trunk:

        gate = (1 - t) * gate_image + t * hint,   t = clamp(|2 * hint - 1|, 0, 1)

    `gate_shift` is the gate's decision threshold, in logits. Its target was `metalness mean > 0.01`, so
    the boundary the sigmoid learned is an artefact of that arbitrary cut rather than of the error.
    Section 8.21: -0.5 was fitted on dev and improves *both* hold metalness MSE (0.00438 -> 0.00419) and
    the external folder, without retraining. A weight of zero, i.e. the pre-8.21 behaviour, is
    `gate_shift = 0.0`.
    """

    gate_shift = -0.5   # fitted on dev (section 8.21): the 1 %-of-pixels label put the boundary too low

    def gate(self, x):
        g = x[:, 699 : self.pre_end]
        s9 = self.head9(g)
        hint = x[:, 0:1]
        learned = torch.sigmoid(self.g2(torch.relu(self.g1(torch.cat([g, hint, s9], 1))))
                                + self.gate_shift)
        t = (2.0 * hint - 1.0).abs().clamp(0.0, 1.0)
        return (1.0 - t) * learned + t * hint


class DescrConvGateThumb8Hint2(DescrConvGateNet):
    """The per-set summary as *values*: an 8x8x3 box thumbnail instead of the 54 statistics.

    Why this exists: a mean or a standard deviation cannot be moved by a per-pixel augmentation function,
    so a summary made of moments cannot be shown the augmented form of the sample it describes - there is
    no rule turning the moments of `x` into the moments of `f(x)` for a nonlinear or clipping `f`. An
    augmented image paired with un-augmented moments is a training pair that cannot occur at inference,
    and it is a per-image identifier that no augmentation can destroy. A thumbnail is a small *image*, so
    the one per-pixel function the sampled colours get applies to it directly and identically.

    Layout, matching what `work/tg_train.py:build_batch` assembles:
        hint (3) + rgb (669) + chroma (27) + thumbnail (192)     = 891 columns
    The thumbnail is what the gate reads, what `head9` reads, and what the trunk gets, so nothing in the
    model consumes a quantity that could not have been augmented.

    `head9` here is refitted on the thumbnail input (`data/stathead_thumb8.npz`,
    `work/train_stathead_thumb.py`); the old 54 -> 9 weights would be an untrained component against this
    input.
    """

    out_act = "scaled"
    stat_dim = 9
    thumb_dim = 192                # 8x8x3; the 4x4 variant overrides this to 48
    thumb_npz = "stathead_thumb8.npz"
    trunk_reads_thumbnail = True

    @property
    def pre_end(self):
        return 699 + self.thumb_dim

    def __init__(self, hidden=(192, 128, 64, 64), hid=12, head_state=None):
        DescrConvGateNet.__init__(self, hidden, hid)
        _load_stat_buffers(self, self.thumb_npz, head_state)
        first = self.trunk[0]
        extra = self.stat_dim + self.thumb_dim * self.trunk_reads_thumbnail
        self.trunk[0] = nn.Linear(first.in_features + extra, first.out_features)
        self.in_dim += extra
        self.g1 = nn.Linear(self.thumb_dim + 1 + self.stat_dim, 32)
        self.g2 = nn.Linear(32, 1)
        nn.init.zeros_(self.g2.weight)
        nn.init.constant_(self.g2.bias, 2.0)
        self.gate_shift = -0.5

    def head9(self, g):
        """Thumbnail values -> nine per-material output statistics in raw units."""
        return thumbnail_prior(g, self.sh_mu, self.sh_sd, self.sh_zmu, self.sh_w0,
                               self.sh_b0, self.sh_w1, self.sh_b1, self.sh_w2, self.sh_b2)

    def gate(self, x):
        th = x[:, 699 : self.pre_end]
        return self._gate(th, x[:, 0:1], self.head9(th))

    gate_floor = 0.0               # see DescrConvGateThumb8PriorGateFloor

    def _gate(self, th, hint, s9):
        learned = torch.sigmoid(self.g2(torch.relu(self.g1(torch.cat([th, hint, s9], 1))))
                                + self.gate_shift)
        if self.gate_floor:
            # The metalness output is base * gate, so `gate -> 0` is an absorbing wall: the trunk's metal
            # branch stops receiving gradient exactly when the gate has shut, and nothing pulls it back.
            # A floor on the *learned* branch keeps a gradient path open. The hint term is left alone, so
            # hint = 0 still means exactly 0 and hint = 1 still means exactly 1.
            learned = self.gate_floor + (1.0 - self.gate_floor) * learned
        t = (2.0 * hint - 1.0).abs().clamp(0.0, 1.0)
        return (1.0 - t) * learned + t * hint

    def forward(self, x, thumb=None, *, prior=None):
        if x.shape[1] < self.pre_end:
            raise RuntimeError(f"{type(self).__name__} needs the full {self.pre_end}-column layout "
                               f"(hint+rgb+chroma+{self.thumb_dim}-value thumbnail)")
        hint = x[:, 0:1]
        th = x[:, 699 : self.pre_end]
        s9 = self.head9(th) if prior is None else prior
        desc, chroma = x[:, :672].clone(), x[:, 672:699]
        desc[:, :3] = hint
        features = [desc, chroma, self._local(desc), s9]
        if self.trunk_reads_thumbnail:
            features.append(th)
        z = torch.cat(features, 1)
        base = self.head(self.out(self.trunk(z)))
        self.last_base = base
        self.last_gate = self._gate(th, hint, s9)
        return torch.cat([base[:, :2], base[:, 2:3] * self.last_gate], 1)


class DescrConvGateThumb4Hint2(DescrConvGateThumb8Hint2):
    """The same design with a 4x4x3 = 48-value thumbnail instead of 8x8x3 = 192.

    Fewer summary values, 32 256 fewer parameters (195 464 in total, inside the 163 279 +/- 25 % bracket,
    where the 8x8 version sits at 227 720 and above it). The point of the pair is the canary: if a summary is
    an identity channel then a coarser one should still identify the two images of the pair, and this is the
    arm that measures whether it does.
    """

    thumb_dim = 48
    thumb_npz = "stathead_thumb4.npz"


class DescrConvGateThumb8Prior(DescrConvGateThumb8Hint2):
    """Condition the pixel trunk through the frozen nine-value prior."""

    trunk_reads_thumbnail = False


class DescrConvGateThumb8PriorGateFloor(DescrConvGateThumb8Prior):
    """The compact arm with a floor on the gate's learned branch.

    `out_metal = base_metal * gate`. With `gate = sigmoid(...)` the shut gate is an absorbing boundary: the
    trunk's metalness branch receives gradient in proportion to `gate`, so once the gate has closed nothing
    pulls it open again, and the channel sits at exactly 0 (monMSE 0.06167 is the all-zero value; that is
    the state every unstable run fell into). A floor keeps that path alive: `gate >= gate_floor` whenever the
    hint is neutral, while hint 0 and hint 1 still force exactly 0 and exactly 1. The gate is the only
    multiplicative coupling in the model, which is why it is the first thing to try. REPORT section 9.
    """

    gate_floor = 0.02


class DescrConvGateThumb8PriorLinear(DescrConvGateThumb8Prior):
    """The compact arm with the output head as a plain linear map instead of the stretched sigmoid.

    `1.2*sigmoid(pre) - 0.1` confines the training-time output to [-0.1, 1.1] and bounds its derivative
    by 1.2/4 = 0.3, with a slope of 0.092 at exactly 0 and exactly 1. A linear head has slope 1
    everywhere, so a pixel sitting at 0 or 1 is pulled as hard as one at 0.5, and the loss sees the same
    number the metric sees at inference. Nothing else about the arm changes: same trunk, same summary
    block, same gate, same optimiser.
    """

    out_act = "linear"


GATE_ROW_CAP = 32.0


def _clip_with_slope(pre, slope_out):
    """Clamp to [0, 1], with the gradient defined as we like it: 1 inside the band, `slope_out` outside.

    Forward is exactly `clamp(pre, 0, 1)`; only the derivative changes. Written as
    `surrogate + (value - surrogate).detach()` so the forward is the value and the backward is the
    surrogate's slope - the opposite arrangement of a straight-through estimator, which would give the
    value's slope and ignore the surrogate.
    """
    val = pre.clamp(0.0, 1.0)
    if slope_out == 1.0:
        return pre + (val - pre).detach()          # straight-through, bit-identical to the old path
    inside = ((pre > 0.0) & (pre < 1.0)).to(pre.dtype)
    slope = inside + (1.0 - inside) * slope_out
    surrogate = pre * slope
    return surrogate + (val - surrogate).detach()


def _row_unit(w, b, cap=GATE_ROW_CAP):
    """Cap each output unit's augmented norm sqrt(||w_i||^2 + b_i^2) at `cap`; shorter rows are untouched.

    Why a cap and not a rescale: a rescale to unit norm deletes the magnitude the gate needs to place its
    threshold relative to its bias. Why `cap` and not a bound of 1: at step 1,171 the gate's rows were
    7-20 and its value was already 81 % at the floor and 19 % at the top, so the decision does not need
    more than this; 32 leaves 60 % of headroom over the largest row it used before the inflation began.

    The bias is inside the norm because it is the *same* gauge freedom: `clip(pre)` is invariant to any
    positive scaling of `(w, b)`, so capping only `w` would let the bias carry the runaway.

    The scale is detached, so no gradient flows through the norm: `sqrt(0)` has an infinite derivative and
    `inf * 0` is NaN, which is exactly what broke the previous attempt on the all-zero `g3` row. Here a
    zero row has scale 1 and gradient 1 - no NaN is reachable.
    """
    nrm = torch.sqrt(w.square().sum(dim=1, keepdim=True) + b.square().unsqueeze(1))
    scale = (cap / nrm.clamp_min(1e-6)).clamp_max(1.0).detach()
    return w * scale, b * scale.squeeze(1)



class GateTwoHiddenClamp:
    """An opt-in replacement for the gate's shape, so no existing checkpoint's architecture changes.

    The base arm's gate is `202 -> 32 relu -> 1 sigmoid`. That sigmoid is a saturating activation sitting
    on the one quantity that multiplies the metalness channel (`out_metal = base_metal * gate`), so both of
    its rails are absorbing: at a rail the gate's own gradient is zero, and the metalness branch's gradient
    is zero with it because that branch is multiplied by the gate.

    This gate is `202 -> 32 relu -> 32 relu -> 1 linear`, and the linear value is clamped to [0, 1] *as a
    value* while the gradient passes through the clamp unchanged - a straight-through clamp. So the gate is
    a mask in [0, 1] at every use, but there is no point at which its derivative is zero, on either side or
    inside the range. `g3` is zero-weight and biased so the gate starts at exactly 1.0 (relu is not needed:
    the value is the clamped linear output, `clamp(1.5 - 0.5) = 1.0`), which means metalness passes through
    unattenuated at step 0 rather than starting at the old sigmoid's 0.818.
    """

    def __init__(self, *a, **k):
        super().__init__(*a, **k)
        self.g2 = nn.Linear(32, 32)
        self.g3 = nn.Linear(32, 1)
        nn.init.zeros_(self.g3.weight)
        nn.init.constant_(self.g3.bias, 1.5)

    gate_norm = False      # see DescrConvGateThumb8PriorLinearGate2HCNorm
    # the gate must not be able to reach exactly 0: at 0 the metalness branch receives no gradient at
    # all (`out_metal = base_metal * gate`), and measured on this arm the gate sat at exactly 0 for 76 %
    # of samples with the metalness channel predicting the all-zero map. The floor is on the learned
    # branch only, so hint 0 still forces exactly 0 and hint 1 still forces exactly 1.
    gate_floor = 0.05
    # `out_metal = base_metal * gate` with the gate clipped to [0, 1] forces the trunk to deliver
    # metalness / gate, and at the 0.05 floor a sample needs base_metal = 20x its target. The trunk
    # answers by thickening every row (measured: uniform row RMS in the run that exploded, sparse in
    # the runs that did not). A gain on the learned branch moves that scale into the gate; the hint
    # override stays exact, so hint 0/1 still forces exactly 0/1.
    gate_gain = 1.0
    # True clamp gradient (0 outside the band) instead of straight-through. The clip's *value* was
    # never the problem; its straight-through *gradient* is: d value/d pre = 1 everywhere means `pre`
    # grows with no restoring force (measured 1e9) while the value ignores it, which is what forces
    # the trunk to supply the metalness amplitude. With the true gradient a rail contributes nothing,
    # so the gate's weights stop being pushed once they are decisive. The floor keeps the metalness
    # path alive if the gate does pin low.
    gate_ste = True
    # The clip's gradient is ours to define. 1.0 = straight-through (a rail keeps full gradient, which
    # is what lets `pre` inflate to 1e9); 0.0 = the true clip (a rail gets nothing, and a gate that
    # starts pinned never moves - measured: g1/g2 frozen at 0.07/0.17 for 800 steps). A leak of 0.1
    # keeps a rail escapable at a tenth of the push, which is the compromise between those two.
    gate_slope = 1.0

    def _gate(self, th, hint, s9):
        x = torch.cat([th, hint, s9], 1)
        if self.gate_norm:
            # Row-normalised gate: each layer's weight rows are rescaled to unit norm, so only their
            # *direction* trains and the pre-activation is bounded by the hidden activations instead of by
            # an unbounded weight magnitude. Measured on the unnormalised gate, the pre-activation reached
            # 2.3e7 by step 22k with the weight norms at 850, while the clamped value was already a hard
            # 0/1 - the clip hides the growth from the loss, so nothing opposes it.
            w1, b1 = _row_unit(self.g1.weight, self.g1.bias)
            w2, b2 = _row_unit(self.g2.weight, self.g2.bias)
            w3, b3 = _row_unit(self.g3.weight, self.g3.bias)
            z = torch.relu(F.linear(x, w1, b1))
            z = torch.relu(F.linear(z, w2, b2))
            pre = F.linear(z, w3, b3) + self.gate_shift
        else:
            z = torch.relu(self.g1(x))
            z = torch.relu(self.g2(z))
            pre = self.g3(z) + self.gate_shift
        if self.gate_gain != 1.0:
            # gain *before* the clip: the gate saturates at 1/gain of the pre-activation it otherwise
            # needs, so it can be decisive while its weights stay small. Value range is unchanged.
            pre = pre * self.gate_gain
        learned = _clip_with_slope(pre, self.gate_slope if not self.gate_ste else 1.0)
        if self.gate_floor:
            learned = self.gate_floor + (1.0 - self.gate_floor) * learned
        t = (2.0 * hint - 1.0).abs().clamp(0.0, 1.0)
        return (1.0 - t) * learned + t * hint


class DescrConvGateThumb8PriorGate2HC(GateTwoHiddenClamp, DescrConvGateThumb8Prior):
    """The compact arm with the two-hidden-layer straight-through-clamp gate."""


class DescrConvGateThumb8PriorLinearGate2HC(GateTwoHiddenClamp, DescrConvGateThumb8PriorLinear):
    """The linear output head *and* the two-hidden-layer straight-through-clamp gate."""


class DescrConvGateThumb8PriorLinearGate2HCx10(DescrConvGateThumb8PriorLinearGate2HC):
    """The linear head with a 10x gain on the gate's learned branch, so the trunk does not have to supply
    the metalness amplitude the clip denies the gate."""

    gate_gain = 10.0


class DescrConvGateThumb8PriorLinearNoGate(DescrConvGateThumb8PriorLinear):
    """No gate at all: `out_metal = base_metal`, and the gate's subnetwork does not exist.

    Not `gate_floor = 1.0`. That makes the gate an exact identity *functionally*, but its 7,585 parameters
    stay in the optimiser: their gradient is exactly zero, so Adam's moments stay zero, but AdamW's decay
    still moves them every step. Neutral for the output, not neutral for weight-level analysis - an inert
    subnetwork that drifts is a confound in exactly the measurements this ablation is supposed to support.

    So `g1`/`g2`/`g3` are removed. Consequences, stated: 7,585 fewer parameters than the gated arms (the
    count is now honest); the metallicity hint no longer reaches the output, since it entered metalness
    only through the gate; and `gate_lambda` has no gradient, so this arm runs with `--gate_lambda 0`.
    """

    out_act = "linear"

    def __init__(self, *a, **k):
        super().__init__(*a, **k)
        for name in ("g1", "g2", "g3"):
            if hasattr(self, name):
                delattr(self, name)

    def forward(self, x, thumb=None, *, prior=None):
        if x.shape[1] < self.pre_end:
            raise RuntimeError(f"{type(self).__name__} needs the full {self.pre_end}-column layout "
                               f"(hint+rgb+chroma+{self.thumb_dim}-value thumbnail)")
        hint = x[:, 0:1]
        th = x[:, 699:self.pre_end]
        s9 = self.head9(th) if prior is None else prior
        desc, chroma = x[:, :672].clone(), x[:, 672:699]
        desc[:, :3] = hint
        features = [desc, chroma, self._local(desc), s9]
        if self.trunk_reads_thumbnail:
            features.append(th)
        base = self.head(self.out(self.trunk(torch.cat(features, 1))))
        self.last_base = base
        return base


class DescrConvGateThumb8PriorLinearG10Hard(DescrConvGateThumb8PriorLinearGate2HCx10):
    """10x gain before the clip, and the clip with its true gradient: a rail contributes no gradient, so
    the gate stops being pushed once it is decisive and its weights cannot inflate.

    With a true-gradient clip the initialisation must sit *inside* the band, or the gate starts at a rail
    with zero gradient and never moves: measured with the inherited bias, `g1`/`g2` stayed at 0.07/0.17
    from step 201 to 1,007 and metalness sat at 0.0588 (the all-zero value is 0.0617). `g3`'s bias is
    therefore set so that `gain * (bias + gate_shift) = 0.5`, i.e. the gate starts at 0.5 with gradient 1.
    """

    gate_ste = False
    gate_slope = 0.1

    def __init__(self, *a, **k):
        super().__init__(*a, **k)
        nn.init.zeros_(self.g3.weight)
        nn.init.constant_(self.g3.bias, 0.5 / self.gate_gain - self.gate_shift)


class DescrConvGateThumb8PriorLinearGate2HCNorm(DescrConvGateThumb8PriorLinearGate2HC):
    """The linear head with a row-normalised clamp gate: the gate trains direction only, so its
    pre-activation cannot run away while the clamped value hides the growth from the loss."""

    gate_norm = True


class NormalisedTrunk:
    """BatchNorm1d on the trunk input and after every trunk Linear, before its activation.

    The trunk input is 756 concatenated quantities from five sources with five different scales - raw RGB
    samples in [0,1], chroma in [-1,1], the local conv features (already normalised inside `_local`), the
    nine statistics-block outputs in raw output units, and the 192 thumbnail values in [0,1] - fed straight
    into a Linear with nothing between them. Measured on the unnormalised trunk, `trunk.0`'s row-norm
    median went 0.81 -> 3.43 in 4,700 steps while `trunk.6` moved 0.59 -> 1.07: the first layer absorbs the
    scale, and the growth propagates.

    Placement follows the same rule the summariser's own BatchNorms follow: one normaliser on the input to a
    stack, one after each affine map, none after the output head (that is the answer) and none inside
    `_local` (it already has two).
    """

    trunk_norm = False     # see DescrConvGateThumb8PriorLinearNorm

    def _make_trunk_norms(self):
        first = self.trunk[0]
        self.tbn_in = nn.BatchNorm1d(first.in_features)
        self.tbns = nn.ModuleList([nn.BatchNorm1d(l.out_features)
                                   for l in self.trunk if isinstance(l, nn.Linear)])

    def _trunk_forward(self, z):
        h = self.tbn_in(z) if self.trunk_norm else z
        linears = [l for l in self.trunk if isinstance(l, nn.Linear)]
        for i, lin in enumerate(linears):
            h = lin(h)
            if self.trunk_norm:
                h = self.tbns[i](h)
            h = torch.nn.functional.leaky_relu(h, 0.1)
        return h


class DescrConvGateThumb8PriorLinearNorm(NormalisedTrunk, DescrConvGateThumb8PriorLinearGate2HCNorm):
    """Linear head, capped gate, and BatchNorm1d on the trunk input and after each trunk Linear."""

    trunk_norm = True

    def __init__(self, *a, **k):
        super().__init__(*a, **k)
        self._make_trunk_norms()

    def forward(self, x, thumb=None, *, prior=None):
        if x.shape[1] < self.pre_end:
            raise RuntimeError(f"{type(self).__name__} needs the full {self.pre_end}-column layout "
                               f"(hint+rgb+chroma+{self.thumb_dim}-value thumbnail)")
        hint = x[:, 0:1]
        th = x[:, 699:self.pre_end]
        s9 = self.head9(th) if prior is None else prior
        desc, chroma = x[:, :672].clone(), x[:, 672:699]
        desc[:, :3] = hint
        features = [desc, chroma, self._local(desc), s9]
        if self.trunk_reads_thumbnail:
            features.append(th)
        z = torch.cat(features, 1)
        base = self.head(self.out(self._trunk_forward(z)))
        self.last_base = base
        self.last_gate = self._gate(th, hint, s9)
        return torch.cat([base[:, :2], base[:, 2:3] * self.last_gate], 1)


class DescrConvGateStat9Hint2StatsS9(DescrConvGateStat9Hint2Stats):
    """Section 8.20: the image-level level is the statistics head's metalness mean, not a classifier.

    The gate exists to supply "how metallific is this image". The model already predicts that number:
    `head9` returns the metalness mean of the texture as a regression target, and over the 384 materials
    it has MAE 0.037 (corr 0.906) while the 54 -> 32 -> 1 classifier trained against a 1 %-of-pixels
    threshold has MAE 0.206 (corr 0.753) and saturates. Using the regression means the trunk only has to
    learn the *shape* (base * level = target), and a wrong level is a scaling error rather than a
    flood of false metal.

        level = (1 - t) * s9_metal_mean + t * hint,   t = clamp(|2 * hint - 1|, 0, 1)

    The hint keeps the section 8.17 semantics: at 0.5 the frozen regression decides, at 0 or 1 the human
    does, and the trunk still supplies the spatial structure.
    """

    def gate(self, x):
        g = x[:, 699 : self.pre_end]
        s9 = self.head9(g)
        hint = x[:, 0:1]
        level = s9[:, 2:3].clamp(0.0, 1.0)
        t = (2.0 * hint - 1.0).abs().clamp(0.0, 1.0)
        return (1.0 - t) * level + t * hint


class DescrConvGateStat9HintOverride(DescrConvGateStat9Hint):
    """Same as above, except the human's hint can overrule the image-level gate.

    The gate multiplies the trunk's metalness by one scalar learned from image statistics, so a
    confident pixel model overrules the hint: on wood, hint = 1 barely moved the map (0.000 -> 0.030)
    even though the instruction was "this is a metal material". The override makes the gate yield in
    proportion to how specific the hint is:

        gate = (1 - t) * gate_image + t * hint,   t = clamp(|2 * hint - 1|, 0, 1)

    At hint 0.5 (bulk) t = 0 and the gate is exactly the learned one, unchanged. At 0 or 1 the
    human's value takes over the image-level metallicity while the trunk still supplies the spatial
    structure, so hint = 1 on a wooden plank yields that plank read as metal rather than a flat white
    block, and hint = 0 yields no metal at all.
    """

    def gate(self, x):
        g = x[:, 699 : self.pre_end]
        s9 = self.head9(g)
        hint = x[:, 0:1]
        learned = torch.sigmoid(self.g2(torch.relu(self.g1(torch.cat([g, hint, s9], 1)))))
        t = (2.0 * hint - 1.0).abs().clamp(0.0, 1.0)
        return (1.0 - t) * learned + t * hint


class DescrConvGateStatMetal(DescrConvGateStatClass):
    """Gate-only prior using just the three memorised *metalness* statistics.

    Nine near-unique numbers per material act as a material ID and the gate can overfit through
    them; three numbers about the one channel the gate decides about are the minimum that still
    carries the prior's meaning.
    """

    def __init__(self, hidden=(192, 128, 64, 64), hid=12):
        super().__init__(hidden, hid)
        self.g1 = nn.Linear(self.gate_dim + 3, 32)
        nn.init.kaiming_uniform_(self.g1.weight, a=5 ** 0.5)

    def gate(self, x):
        return torch.sigmoid(
            self.g2(torch.relu(self.g1(torch.cat([x[:, 699 : self.pre_end], x[:, self.pre_end + 6 :]], 1))))
        )


class DescrConvGateGain(DescrConvGateNet):
    """The recommended design plus the per-channel logit gain (3x1 before the sigmoid)."""

    out_gain = True


class DescrConvGateLin(DescrConvGateNet):
    """The recommended design with a linear output head (clamped to [0, 1] at inference)."""

    out_act = "linear"


class DescrConvGateScaled(DescrConvGateNet):
    """The recommended design with 1.2 * sigmoid(logit) - 0.1 as the output head."""

    out_act = "scaled"


class DescrNetScaled(DescrNet):
    """descrnet with the scaled sigmoid head, for the same comparison one level down."""

    out_act = "scaled"


class DescrConvGateLinClamp(DescrConvGateNet):
    """The recommended design with a linear head clamped inside the loss as well as at inference."""

    out_act = "linear_clamped"


class DescrNetLin(DescrNet):
    """descrnet with a linear output head, for the same comparison one level down."""

    out_act = "linear"


class DescrConvGateStatClassScaled(DescrConvGateStatClass):
    """The frozen-statistics gate prior on the live-gradient head (section 8.10, retested)."""

    out_act = "scaled"


class DescrTexGateScaled(DescrTexGateNet):
    """Per-octave texture MAD features with the scaled head (section 8.8, retested)."""

    out_act = "scaled"


class DescrConvGatePrior(DescrConvGateNet):
    """Gate on the generalising metalness-prevalence prior alone (2 parameters).

    The prior is computed from the same 54 whole-texture statistics the model already receives, using
    fixed coefficients fitted in work/fit_prior.py: six image statistics (luma, saturation,
    fine-scale energy, coarse luma, channel spread, chroma ratio) into a ridge regression whose
    family-grouped cross-validation is 0.784x the fold mean.  Nothing here can memorise a material.
    """

    out_act = "scaled"

    def __init__(self, hidden=(192, 128, 64, 64), hid=12):
        super().__init__(hidden, hid)
        ck = np.load(Path(__file__).resolve().parent.parent.parent / "data" / "prior_ridge.npz")
        self.register_buffer("prior_mu", torch.from_numpy(ck["mu"]))
        self.register_buffer("prior_sd", torch.from_numpy(ck["sd"]))
        self.register_buffer("prior_w", torch.from_numpy(ck["w"]))
        self.g1 = nn.Linear(1, 1)
        nn.init.zeros_(self.g1.weight)
        nn.init.constant_(self.g1.bias, 2.0)

    def prior(self, gstats):
        """gstats [N,54] -> predicted metalness prevalence [N]."""
        g = gstats
        luma = g[:, 0:3].mean(1)
        mx = g[:, 0:3].amax(1)
        mn = g[:, 0:3].amin(1)
        sat = (mx - mn) / mx.clamp_min(1e-6)
        fine = g[:, 3:6].mean(1)
        coarse = g[:, 24:27].mean(1)
        spread = g[:, 0:3].std(1)
        chroma = mx / g[:, 0:3].mean(1).clamp_min(1e-6)
        f = torch.stack([luma, sat, fine, coarse, spread, chroma], 1)
        z = (f - self.prior_mu) / self.prior_sd
        z = torch.cat([z, torch.ones(z.shape[0], 1)], 1)
        return (z @ self.prior_w).clamp(0.0, 1.0)

    def gate(self, x):
        p = self.prior(x[:, 699:]).unsqueeze(1)
        return torch.sigmoid(self.g1(p))


class DescrGlobalNet(DescriptorMLP):
    """DescrNet plus a 54-number whole-texture octave fingerprint (non-leaky global context).

    The baseline's only global context is nine samples of each coarse octave inside a fixed
    +-256 px window -- a local, not a global, view (and a 16-unit code must hold all of it).
    Here the per-pixel input additionally carries the mean and standard deviation of every one
    of the 9 octaves over the *whole* texture, so material identity is available directly
    instead of having to be inferred from a local window.
    """

    use_hint = False
    affine_head = False
    needs_stats = True
    stat_dim = 54

    def __init__(self, hidden=(192, 128, 64, 64)):
        self.in_dim = 672 + self.stat_dim
        super().__init__(hidden)



# --------------------------------------------------------------------------- A: msunet
class MSUNet(Base):
    """Multi-scale encoder/decoder, skip connections, global context vector."""

    has_global = True

    def __init__(self, ch=(16, 22, 30, 38, 44), gdim=32, deep=True):
        super().__init__()
        c0, c1, c2, c3, c4 = ch
        self.gdim = gdim
        self.stem = ConvB(3, c0)
        self.e1 = Seq(ConvB(c0, c1), Res(c1))
        self.e2 = Seq(ConvB(c1, c2), Res(c2))
        self.e3 = Seq(ConvB(c2, c3), Res(c3))
        self.e4 = Seq(ConvB(c3, c4), *([Res(c4)] if deep else []))
        self.radius = 104
        self.gview = GlobalView(gdim)
        self.gh = nn.Linear(gdim, c4)
        nn.init.zeros_(self.gh.weight)
        nn.init.zeros_(self.gh.bias)
        self.d3 = Seq(ConvB(c4 + c3, c3, k=1), Res(c3))
        self.d2 = Seq(ConvB(c3 + c2, c2, k=1), Res(c2))
        self.d1 = Seq(ConvB(c2 + c1, c1, k=1), *([Res(c1)] if deep else []))
        self.d0 = Seq(ConvB(c1 + c0, c0, k=1))
        self.head = nn.Conv2d(c0, 3, 1)

    def forward(self, x, thumb=None):
        mode = self.pad_mode
        h0 = self.stem(x, mode)
        h1 = self.e1(downsample(h0, mode), mode)
        h2 = self.e2(downsample(h1, mode), mode)
        h3 = self.e3(downsample(h2, mode), mode)
        h4 = self.e4(downsample(h3, mode), mode)
        gv = self._gvec(x, thumb)
        if gv.shape[1]:
            h4 = h4 + gv[..., None, None]
        d = self.d3(torch.cat([F.interpolate(h4, size=h3.shape[-2:], mode="nearest"), h3], 1), mode)
        d = self.d2(torch.cat([F.interpolate(d, size=h2.shape[-2:], mode="nearest"), h2], 1), mode)
        d = self.d1(torch.cat([F.interpolate(d, size=h1.shape[-2:], mode="nearest"), h1], 1), mode)
        d = self.d0(torch.cat([F.interpolate(d, size=h0.shape[-2:], mode="nearest"), h0], 1), mode)
        return torch.sigmoid(self.head(d))


# --------------------------------------------------------------------------- B: dilated
class DilatedNet(Base):
    """Single-resolution dilated stack: no decimation, large RF, full-res features."""

    has_global = True

    def __init__(self, c=48, dilations=(1, 2, 4, 8, 16, 32), gdim=32):
        super().__init__()
        self.gdim = gdim
        self.stem = ConvB(3, c)
        self.dil = list(dilations)
        self.convs = nn.ModuleList([nn.Conv2d(c, c, 3, dilation=d, bias=False) for d in self.dil])
        self.bns = nn.ModuleList([nn.BatchNorm2d(c) for _ in self.dil])
        rf = 3 + 2 * sum(self.dil) + 2 * len(self.dil)
        self.radius = (rf + 1) // 2 + 2
        self.gview = GlobalView(gdim)
        self.gh = nn.Linear(gdim, c)
        nn.init.zeros_(self.gh.weight)
        nn.init.zeros_(self.gh.bias)
        self.mix = ConvB(c, c)
        self.head = nn.Conv2d(c, 3, 1)

    def forward(self, x, thumb=None):
        mode = self.pad_mode
        h = self.stem(x, mode)
        gv = self._gvec(x, thumb)
        if gv.shape[1]:
            h = h + gv[..., None, None]
        for d, conv, bn in zip(self.dil, self.convs, self.bns):
            y = F.relu(bn(conv(padxy(h, d, mode))), inplace=True)
            h = h + y
        return torch.sigmoid(self.head(self.mix(h, mode)))


# --------------------------------------------------------------------------- C: pyrconv
class PyrConv(Base):
    """Fixed box-pyramid input bands + small learned conv stack + global context."""

    has_global = True

    def __init__(self, c=(24, 32, 40), levels=5, gdim=32):
        super().__init__()
        self.levels = levels
        self.gdim = gdim
        cin = 3 * levels
        c0, c1, c2 = c
        self.stem = ConvB(cin, c0)
        self.b1 = Seq(ConvB(c0, c1), Res(c1))
        self.b2 = Seq(ConvB(c1, c2), Res(c2))
        self.radius = 2 ** levels + 20
        self.gview = GlobalView(gdim)
        self.gh = nn.Linear(gdim, c2)
        nn.init.zeros_(self.gh.weight)
        nn.init.zeros_(self.gh.bias)
        self.d1 = Seq(ConvB(c2 + c1, c1), Res(c1))
        self.d0 = Seq(ConvB(c1 + c0, c0), Res(c0))
        self.head = nn.Conv2d(c0, 3, 1)

    def _bands(self, x, mode):
        feats = [x]
        cur = x
        for _ in range(1, self.levels):
            cur = downsample(cur, mode)
            feats.append(F.interpolate(cur, size=x.shape[-2:], mode="bilinear", align_corners=False))
        return torch.cat(feats, 1)

    def forward(self, x, thumb=None):
        mode = self.pad_mode
        h0 = self.stem(self._bands(x, mode), mode)
        h1 = self.b1(downsample(h0, mode), mode)
        h2 = self.b2(downsample(h1, mode), mode)
        gv = self._gvec(x, thumb)
        if gv.shape[1]:
            h2 = h2 + gv[..., None, None]
        d = self.d1(torch.cat([F.interpolate(h2, size=h1.shape[-2:], mode="nearest"), h1], 1), mode)
        d = self.d0(torch.cat([F.interpolate(d, size=h0.shape[-2:], mode="nearest"), h0], 1), mode)
        return torch.sigmoid(self.head(d))


# --------------------------------------------------------------------------- D: pixctx
class PixelCtx(Base):
    """Per-pixel MLP on a small fixed local patch + blurred context + global vector."""

    has_global = True

    def __init__(self, patch=5, hidden=(384, 192, 96), gdim=32, pm=3):
        super().__init__()
        self.patch, self.pm, self.gdim = patch, pm, gdim
        din = patch * patch * 3 + 3 * (pm + 1) + gdim
        dims = [din, *hidden]
        layers = []
        for a, b in zip(dims[:-1], dims[1:]):
            layers += [nn.Linear(a, b), nn.ReLU()]
        self.trunk = nn.Sequential(*layers)
        self.head = nn.Linear(hidden[-1], 3)
        self.gview = GlobalView(gdim)
        self.gh = None
        self.radius = patch // 2 + 2 * pm + 8

    def forward(self, x, thumb=None):
        mode = self.pad_mode
        p = self.patch // 2
        B, C, H, W = x.shape
        loc = F.unfold(padxy(x, p, mode), self.patch).transpose(1, 2)  # B,HW,3PP
        ctx = [x]
        t = x
        for _ in range(self.pm):
            t = F.avg_pool2d(padxy(t, 1, mode), 3, 1)
            ctx.append(t)
        ctx = torch.cat([c.flatten(2).transpose(1, 2) for c in ctx], -1)  # B,HW,3(P+1)
        gv = self._gvec(x, thumb)
        feat = torch.cat([loc, ctx, gv[:, None, :].expand(B, H * W, gv.shape[1])], -1) if gv.shape[1] else torch.cat([loc, ctx], -1)
        return torch.sigmoid(self.head(self.trunk(feat)).transpose(1, 2).view(B, 3, H, W))


# --------------------------------------------------------------------------- E: block unet
class ConvV(nn.Module):
    """Valid (unpadded) k x k conv + BatchNorm (+ ReLU).  Every conv shrinks the map."""

    def __init__(self, cin, cout, k=3, act=True, stride=1):
        super().__init__()
        self.conv = nn.Conv2d(cin, cout, k, stride=stride, bias=False)
        self.bn = nn.BatchNorm2d(cout)
        self.act = act

    def forward(self, x):
        y = self.bn(self.conv(x))
        return F.relu(y, inplace=True) if self.act else y


class DSV(nn.Module):
    """Valid depthwise 3x3 + pointwise 1x1, each with BatchNorm + ReLU.

    A dense conv2d over (H,W,C) is a 3-dimensional operation; factoring it into a per-channel
    spatial gather (depthwise) and a channel gather (pointwise) is what lets a deep U-Net fit in
    200k weights.  Both parts are valid, so the map shrinks by 2 in each 3x3.
    """

    def __init__(self, cin, cout, stride=1, act=True):
        super().__init__()
        self.dw = nn.Conv2d(cin, cin, 3, stride=stride, groups=cin, bias=False)
        self.bn1 = nn.BatchNorm2d(cin)
        self.pw = nn.Conv2d(cin, cout, 1, bias=False)
        self.bn2 = nn.BatchNorm2d(cout)
        self.act = act

    def forward(self, x):
        x = self.bn1(self.dw(x))
        x = F.relu(x, inplace=True) if self.act else x
        x = self.bn2(self.pw(x))
        return F.relu(x, inplace=True) if self.act else x


class BlockUNetValid(Base):
    """A valid-conv U-Net with cropped skips, sized so a block of k pixels needs k + 240 input px.

    Every conv is valid, so every map shrinks; each decoder level upsamples by 2, crops the
    matching encoder skip to the decoder's size and offset, concatenates, and runs a 1x1 fuse plus
    a depthwise-separable 3x3 block.  The skip crop starts are fixed by the op sequence and do not
    depend on the input size: level 4 (1/16) 0, level 3 (1/8) 4, level 2 (1/4) 12, level 1 (1/2)
    26, level 0 (1/1) 56.

    With channels (48, 64, 80, 96, 112, 112) the nominal support is 241 px.  A 16-pixel block
    therefore needs 16 + 240 = 256 input pixels; the block is cells 62..77 of the 1:1 valid output
    map.  For an arbitrary block k the input is k + 240 and the crop is [62 : 62 + k].
    """

    radius = 120
    valid_out = 240
    mul = 32
    start = 62
    skip_crop = {4: 0, 3: 4, 2: 12, 1: 26, 0: 56}
    pad_mode = "circular"

    def __init__(self, ch=(48, 64, 80, 96, 112, 112), bands=1, stats=False, desc=False, desc_ctx=0, desc_mid=False):
        super().__init__()
        self.ch = tuple(ch)
        self.bands = bands
        self.stats = stats
        self.desc = desc
        self.desc_ctx = desc_ctx
        self.desc_mid = desc_mid
        self.desc_dim = 672 if desc else 0
        c0, c1, c2, c3, c4, c5 = ch
        self.stem = ConvV(3 * bands, c0)
        self.down1 = DSV(c0, c1, stride=2)
        self.e1 = DSV(c1, c1)
        self.down2 = DSV(c1, c2, stride=2)
        self.e2 = DSV(c2, c2)
        self.down3 = DSV(c2, c3, stride=2)
        self.e3 = DSV(c3, c3)
        self.down4 = DSV(c3, c4, stride=2)
        self.e4 = DSV(c4, c4)
        self.down5 = DSV(c4, c5, stride=2)
        self.f4 = ConvV(c5 + c4, c4, k=1)
        self.d4 = DSV(c4, c4)
        self.f3 = ConvV(c4 + c3, c3, k=1)
        self.d3 = DSV(c3, c3)
        self.f2 = ConvV(c3 + c2, c2, k=1)
        self.f1 = ConvV(c2 + c1, c1, k=1)
        self.d1 = DSV(c1, c1)
        self.f0 = ConvV(c1 + c0, c0, k=1)
        self.d0 = DSV(c0, c0)
        self.head = nn.Conv2d(c0, 3, 1)
        self.scales = (2, 4, 8, 16, 32)
        self.stat_dim = 3 * (1 + len(self.scales))
        if stats:
            self.sw1 = nn.Linear(self.stat_dim, 32)
            self.sw2 = nn.Linear(32, 3)
            nn.init.zeros_(self.sw2.weight)
            nn.init.zeros_(self.sw2.bias)
        if desc_mid:
            self.dproj = nn.Conv2d(891, 48, 1)
            self.dadd = nn.Conv2d(48, c4, 1)
        if desc and not desc_mid:
            self.dw1 = nn.Linear(self.desc_dim + 27 + 192, 96)
            self.dw2 = nn.Linear(96, 32)
            self.dw3 = nn.Linear(32, 3)
            nn.init.zeros_(self.dw3.weight)
            nn.init.zeros_(self.dw3.bias)

    @staticmethod
    def _pad_to(x, mul, mode):
        ph = (-x.shape[-2]) % mul
        pw = (-x.shape[-1]) % mul
        if ph or pw:
            x = F.pad(x, (0, pw, 0, ph), mode=mode)
        return x

    @staticmethod
    def _up(u):
        return F.interpolate(u, scale_factor=2, mode="bilinear", align_corners=False)

    def forward(self, x, thumb=None):
        mode = self.pad_mode
        H, W = x.shape[-2:]
        if H < 2 * self.radius + 1 or W < 2 * self.radius + 1:
            raise ValueError(f"{type(self).__name__} needs at least 241x241 input, got {H}x{W}")
        x = self._pad_to(x, self.mul, mode)
        xr = x
        if self.bands > 1:
            planes = [x]
            for k in range(1, self.bands):
                b = F.avg_pool2d(x, 2 ** k, ceil_mode=True)
                planes.append(F.interpolate(b, size=x.shape[-2:], mode="bilinear",
                                            align_corners=False))
            x = torch.cat(planes, 1)
        h0 = self.stem(x)
        h1 = self.e1(self.down1(h0))
        h2 = self.e2(self.down2(h1))
        h3 = self.e3(self.down3(h2))
        h4 = self.e4(self.down4(h3))
        if self.desc_mid:
            dvec = getattr(self, "_desc", None)
            if dvec is not None:
                B = x.shape[0]
                bh, bw = H - 240, W - 240
                dm = dvec.reshape(B, bh, bw, 891).permute(0, 3, 1, 2)
                dm = self.dproj(dm)
                dm = F.interpolate(dm, size=h4.shape[-2:], mode="bilinear", align_corners=False)
                h4 = h4 + self.dadd(dm)
        u = self.down5(h4)
        u = self._up(u)
        d = self.skip_crop[4]
        u = self.d4(self.f4(torch.cat([u, h4[..., d : d + u.shape[-2], d : d + u.shape[-1]]], 1)))
        u = self._up(u)
        d = self.skip_crop[3]
        u = self.d3(self.f3(torch.cat([u, h3[..., d : d + u.shape[-2], d : d + u.shape[-1]]], 1)))
        u = self._up(u)
        d = self.skip_crop[2]
        u = self.f2(torch.cat([u, h2[..., d : d + u.shape[-2], d : d + u.shape[-1]]], 1))
        u = self._up(u)
        d = self.skip_crop[1]
        u = self.d1(self.f1(torch.cat([u, h1[..., d : d + u.shape[-2], d : d + u.shape[-1]]], 1)))
        u = self._up(u)
        d = self.skip_crop[0]
        u = self.d0(self.f0(torch.cat([u, h0[..., d : d + u.shape[-2], d : d + u.shape[-1]]], 1)))
        y = self.head(u)
        s = self.start
        bh, bw = H - 240, W - 240
        y = y[..., s : s + bh, s : s + bw]
        if self.stats:
            planes = [xr]
            for k in self.scales:
                p = F.avg_pool2d(xr, k, ceil_mode=True)
                planes.append(F.interpolate(p, size=xr.shape[-2:], mode="bilinear",
                                            align_corners=False))
            f = torch.cat(planes, 1)[..., s : s + bh, s : s + bw].permute(0, 2, 3, 1)
            q = torch.relu(torch.einsum("bhwc,oc->bhwo", f, self.sw1.weight) + self.sw1.bias)
            q = torch.einsum("bhwc,oc->bhwo", q, self.sw2.weight) + self.sw2.bias
            y = y + q.permute(0, 3, 1, 2)
        if self.desc and not self.desc_mid:
            d = getattr(self, "_desc", None)
            if d is not None:
                q = torch.relu(d @ self.dw1.weight.T + self.dw1.bias)
                q = torch.relu(q @ self.dw2.weight.T + self.dw2.bias)
                q = q @ self.dw3.weight.T + self.dw3.bias
                y = y + q.reshape(y.shape[0], bh, bw, 3).permute(0, 3, 1, 2)
        return y


class BlockUNet(Base):
    """Fully convolutional U-Net whose every output pixel sees a 241x241 window.

    Shape contract: `forward` maps [B,3,H,W] to [B,3,H-240,W-240], so a 256x256 block gives a
    16x16 block.  Only the interior whose whole 241x241 support lies inside the input is emitted;
    the 120-pixel margin is the halo, not padding the model invents.

    Receptive field: 241x241 nominal, by the usual kernel/stride accounting where each stride-2
    down- or up-sampling contributes one coarse cell (2*j) and each 3x3 conv contributes 2*j.
    The first downsampling is a 3x3 stride-2 conv (a 2x2 pool would contribute an odd 1 px and
    make the total width even), the last upsampling is a 4x4 stride-2 transposed conv, and four
    intermediate stages use bilinear 2x upsampling, which costs no parameters and has the same
    support as a transposed conv.  `shift` fixes the output grid so that output (i,j) is the
    prediction for input (120+i, 120+j); `work/check_blockunet.py` measures that with a delta.

    As with every strided U-Net (and with the repo's other conv candidates), the *measured*
    support of a single output pixel wobbles by one coarse step (up to +-16 px at this depth)
    with the 16-pixel phase of the grid; the network is exactly equivariant to shifts that are
    multiples of 16 and only approximately below that.  The nominal 241 is the design target and
    the radius used for halo extraction.

    Depth: 5 downsampling stages (1/32 bottom), 5 upsampling stages back to 1/1.  Every encoder
    level is concatenated into the decoder at the same resolution, so no information has to pass
    through the bottom of the U.  The bottom itself is one 3x3 stride-2 conv, so there is no
    bottleneck block to pass through at all.

    Parameter balance: the concat joints are 1x1 fusions, so the largest single tensor is ~11 % of
    the model rather than an (in+skip) x out x 9 joint.
    """

    radius = 120          # (241 - 1) / 2
    valid_out = 240       # output side = input side - valid_out
    # Sum of the upsampling grid offsets, in input pixels: four bilinear stages contribute
    # -8, -4, -2, -1 (a bilinear 2x up shifts its grid by -j/4 where j is the coarse stride) and the
    # final 4x4 stride-2 transposed conv contributes -1.  The network's full-resolution output
    # therefore sits 16 px up-left of the input grid, and the emitted valid window starts at
    # radius + shift.
    shift = 16
    start = radius + shift
    mul = 32               # all five downsamplings need even sizes
    pad_mode = "circular"

    def __init__(self, ch=(18, 26, 34, 42, 50, 50), raw_head=False):
        super().__init__()
        self.ch = tuple(ch)
        self.raw_head = raw_head
        c0, c1, c2, c3, c4, c5 = ch
        # encoder: 5 downs, one 3x3 at every level except the 1/32 bottom
        self.stem = ConvB(3, c0)
        self.down1 = ConvB(c0, c1, stride=2)
        self.e1 = ConvB(c1, c1)
        self.down2 = ConvB(c1, c2, stride=2)
        self.e2 = ConvB(c2, c2)
        self.down3 = ConvB(c2, c3, stride=2)
        self.e3 = ConvB(c3, c3)
        self.down4 = ConvB(c3, c4, stride=2)
        self.e4 = ConvB(c4, c4)
        self.down5 = ConvB(c4, c5, stride=2)
        # decoder: upsample, 1x1 fuse with the skip, then one 3x3 (none at 1/4)
        self.f4 = ConvB(c5 + c4, c4, k=1)
        self.d4 = ConvB(c4, c4)
        self.f3 = ConvB(c4 + c3, c3, k=1)
        self.d3 = ConvB(c3, c3)
        self.f2 = ConvB(c3 + c2, c2, k=1)
        self.f1 = ConvB(c2 + c1, c1, k=1)
        self.d1 = ConvB(c1, c1)
        self.up0 = nn.ConvTranspose2d(c1, c0, 4, stride=2, padding=1, bias=False)
        self.bn0 = nn.BatchNorm2d(c0)
        self.f0 = ConvB(2 * c0, c0, k=1)
        self.d0 = ConvB(c0, c0)
        self.head = nn.Conv2d(c0 + (3 if raw_head else 0), 3, 1)

    @staticmethod
    def _pad_to(x, mul, mode):
        ph = (-x.shape[-2]) % mul
        pw = (-x.shape[-1]) % mul
        if ph or pw:
            x = F.pad(x, (0, pw, 0, ph), mode=mode)
        return x

    def forward(self, x, thumb=None):
        mode = self.pad_mode
        H, W = x.shape[-2:]
        if H < 2 * self.radius + 1 or W < 2 * self.radius + 1:
            raise ValueError(f"{type(self).__name__} needs at least 241x241 input, got {H}x{W}")
        xp = self._pad_to(x, self.mul, mode)
        h0 = self.stem(xp, mode)
        h1 = self.e1(self.down1(h0, mode), mode)
        h2 = self.e2(self.down2(h1, mode), mode)
        h3 = self.e3(self.down3(h2, mode), mode)
        h4 = self.e4(self.down4(h3, mode), mode)
        u = self.down5(h4, mode)
        u = F.interpolate(u, size=h4.shape[-2:], mode="bilinear", align_corners=False)
        u = self.d4(self.f4(torch.cat([u, h4], 1), mode), mode)
        u = F.interpolate(u, size=h3.shape[-2:], mode="bilinear", align_corners=False)
        u = self.d3(self.f3(torch.cat([u, h3], 1), mode), mode)
        u = F.interpolate(u, size=h2.shape[-2:], mode="bilinear", align_corners=False)
        u = self.f2(torch.cat([u, h2], 1), mode)
        u = F.interpolate(u, size=h1.shape[-2:], mode="bilinear", align_corners=False)
        u = self.d1(self.f1(torch.cat([u, h1], 1), mode), mode)
        u = F.conv_transpose2d(u, self.up0.weight, stride=2, padding=1)
        u = F.relu(self.bn0(u), inplace=True)
        u = self.d0(self.f0(torch.cat([u, h0], 1), mode), mode)
        if self.raw_head:
            u = torch.cat([u, xp], 1)
        y = self.head(u)
        s = self.start
        return y[:, :, s : H - self.radius + self.shift, s : W - self.radius + self.shift]


class DescrBlock(Base):
    """The 891-d per-pixel feature set for a 16x16 output block, plus a shallow conv on the block grid.

    No image backbone and no downsampling bottleneck: the input is the fixed
    multi-octave descriptor (672) + chroma (27) + thumbnail (192) computed for
    the block's own output pixels, then two 3x3 convs over the 16x16 grid add
    spatial coherence.
    """

    radius = 120
    mul = 32
    valid_out = 240
    desc_dim = 672
    desc_ctx = 0
    pad_mode = "circular"

    gate_shift = -0.5

    def __init__(self, h1=128, h2=64, hc=48, local=True, lhid=12, gate=True):
        super().__init__()
        self.local = local
        self.lhid = lhid
        if local:
            self.l1 = nn.Conv2d(3, lhid, 3)
            self.lb1 = nn.BatchNorm2d(lhid)
            self.l2 = nn.Conv2d(lhid, lhid, 3)
            self.lb2 = nn.BatchNorm2d(lhid)
            self.t1 = nn.Linear(891 + 4 * lhid, h1)
        else:
            self.t1 = nn.Linear(891, h1)
        self.t2 = nn.Linear(h1, h2)
        self.c1 = nn.Conv2d(h2, hc, 3, padding=1)
        self.b1 = nn.BatchNorm2d(hc)
        self.c2 = nn.Conv2d(hc, hc, 3, padding=1)
        self.b2 = nn.BatchNorm2d(hc)
        self.head = nn.Conv2d(hc, 3, 1)
        self.gate = gate
        if gate:
            self.g1 = nn.Linear(192, 32)
            self.g2 = nn.Linear(32, 1)
            nn.init.zeros_(self.g2.weight)
            nn.init.constant_(self.g2.bias, 2.0)

    def forward(self, x, thumb=None):
        d = getattr(self, "_desc", None)
        if d is None:
            raise RuntimeError("DescrBlock needs _desc")
        d0 = d
        bh, bw = x.shape[-2] - 240, x.shape[-1] - 240
        B = x.shape[0]
        if self.local:
            g = d[:, 3:246].reshape(-1, 81, 3).permute(0, 2, 1).reshape(-1, 3, 9, 9)
            h1 = F.relu(self.lb1(self.l1(g)))
            c1 = h1[:, :, 3, 3]
            if self.training:
                c2 = F.relu(self.lb2(self.l2(h1)))[:, :, 2, 2]
            else:
                center = h1[:, :, 2:5, 2:5].reshape(len(h1), -1)
                c2 = F.linear(center, self.l2.weight.flatten(1))
                c2 = F.relu(self.lb2(c2[:, :, None, None]))[:, :, 0, 0]
            tex = (h1 - c1[:, :, None, None]).abs().mean((2, 3))
            gavg = h1.mean((2, 3))
            d = torch.cat([d, c1, c2, tex, gavg], 1)
        z = F.relu(self.t1(d))
        z = F.relu(self.t2(z))
        z = z.reshape(B, bh, bw, -1).permute(0, 3, 1, 2)
        z = F.relu(self.b1(self.c1(z)))
        z = F.relu(self.b2(self.c2(z)))
        y = self.head(z)
        if self.gate:
            g = torch.sigmoid(self.g2(F.relu(self.g1(d0[:, 699:]))) + self.gate_shift)
            y = torch.cat([y[:, :2], y[:, 2:3] * g.reshape(B, 1, bh, bw)], 1)
        return y


REGISTRY = {
    "baseline": DescriptorMLP,
    "descrnet": DescrNet,
    "descrnet_gain": DescrNetGain,
    "descrnet_lin": DescrNetLin,
    "base_nohint": BaselineNoHint,
    "base_wide": BaselineWide,
    "base_noaffine": BaselineNoAffine,
    "base_nohint_noaff": BaseNoHintNoAffine,
    "descrglobal": DescrGlobalNet,
    "descrcolour": DescrNetColour,
    "descrgate": DescrGateNet,
    "descrstat": DescrStatNet,
    "descrgas": DescrGateStat,
    "descrtex": DescrTexGateNet,
    "descrconv": DescrConvNet,
    "descrconvgate": DescrConvGateNet,
    "descrconvgate_thumb8hint2": DescrConvGateThumb8Hint2,
    "descrconvgate_thumb4hint2": DescrConvGateThumb4Hint2,
    "descrconvgate_thumb8prior": DescrConvGateThumb8Prior,
    "descrconvgate_thumb8prior_gf": DescrConvGateThumb8PriorGateFloor,
    "descrconvgate_thumb8prior_linear": DescrConvGateThumb8PriorLinear,
    "descrconvgate_thumb8prior_gate2hc": DescrConvGateThumb8PriorGate2HC,
    "descrconvgate_thumb8prior_linear_gate2hc": DescrConvGateThumb8PriorLinearGate2HC,
    "descrconvgate_thumb8prior_linear_gate2hcx10": DescrConvGateThumb8PriorLinearGate2HCx10,
    "descrconvgate_thumb8prior_linear_g10hard": DescrConvGateThumb8PriorLinearG10Hard,
    "descrconvgate_thumb8prior_linear_nogate": DescrConvGateThumb8PriorLinearNoGate,
    "descrconvgate_thumb8prior_linear_gate2hcn": DescrConvGateThumb8PriorLinearGate2HCNorm,
    "descrconvgate_thumb8prior_linear_norm": DescrConvGateThumb8PriorLinearNorm,
    "descrconvgate_lin": DescrConvGateLin,
    "descrconvgate_linclamp": DescrConvGateLinClamp,
    "descrconvgate_scaled": DescrConvGateScaled,
    "descrconvgate_prior": DescrConvGatePrior,
    "descrconvgate_stat9": DescrConvGateStat9,
    "descrconvgate_stat9hint": DescrConvGateStat9Hint,
    "descrconvgate_stat9hint2": DescrConvGateStat9HintOverride,
    "descrconvgate_stat9hint2st": DescrConvGateStat9HintStats,
    "descrconvgate_stat9hint2st2": DescrConvGateStat9Hint2Stats,
    "descrconvgate_stat9hint2s9": DescrConvGateStat9Hint2StatsS9,
    "descrconvgate_stat9hint2stng": DescrConvGateStat9HintStatsNoGate,
    "descrconvgategate_scaled": DescrConvGateStatClassScaled,
    "descrtex_scaled": DescrTexGateScaled,
    "descrnet_scaled": DescrNetScaled,
    "descrconvgate_gain": DescrConvGateGain,
    "descrconvgs": DescrConvGateStat,
    "descrconvgategate": DescrConvGateStatClass,
    "descrconvgatemetal": DescrConvGateStatMetal,
    "blockunet": BlockUNet,
    "blockunet_valid": BlockUNetValid,
    "descrblock": DescrBlock,
    "msunet": MSUNet,
    "dilated": DilatedNet,
    "pyrconv": PyrConv,
    "pixctx": PixelCtx,
}


def build(name, **kw):
    return REGISTRY[name](**kw)



























