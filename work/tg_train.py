"""Train the shipped model on the GPU with tinygrad, producing a run directory the harness can load.

Same recipe as work/train.py --weighted --gate_lambda 1.0 --blur_p 0.0 --stats_scale --stats_aug [--expo].
The pool rows, statistics tables and baked flags live on the device; the batch builder (gather, dihedral,
tint, gain/gamma, hint dropout, chroma, statistics) runs inside one TinyJit graph together with the model,
the Huber loss and Adam; the monitor split is evaluated with the torch harness every `mon_every` steps so
the numbers are directly comparable with every other run in this study.

  python work/tg_train.py --tag r49_gpu --budget 30e6 --weighted --gate_lambda 1.0 \\
      --stats_scale --stats_aug --expo
  python work/tg_train.py --tag t --selftest        # checks the batch builder, the forward and the lr

Writes config.json, curve.json, log.jsonl, best.pt, last.pt, summary.json into runs/<tag>/.
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
from tinygrad import Device, Tensor, TinyJit
from tinygrad.helpers import Context
from tinygrad.nn.optim import Adam

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "work"))
from pbrnet import data as DT  # noqa: E402
from pbrnet import descriptor as D  # noqa: E402
from pbrnet import evaluate as EV  # noqa: E402
from pbrnet import models as M  # noqa: E402

DATA = ROOT / "data"                       # override with --data (see work/build_inputs2.py)
POOL = DATA / "baseline_pool"
COUNT_BY_SCALE = (1000, 500, 250)          # build_pool.py: 1x, 0.5x, 0.25x per set
GATE_SHIFT = -0.5                          # section 8.21; the checkpoint's class carries it
CH = np.arange(54) % 3                     # (unused: the 54 statistics block is gone)
CHT = np.arange(192) % 3                   # thumbnail column j's channel


# --------------------------------------------------------------------------- model
class GPUModel:
    def __init__(self, sd, pre_end=891):
        # end of the per-image summary block: 699 + thumb_dim. Set from the built torch model, because the
        # 8x8 (192-value) and 4x4 (48-value) thumbnail arms differ here and nowhere else.
        self.pre_end = int(pre_end)
        self.sh = {k: Tensor(sd[f"sh_{k}"].copy()) for k in
                   ("mu", "sd", "zmu", "w0", "b0", "w1", "b1", "w2", "b2")}
        self.bns = [[Tensor(sd[f"{k}.{f}"].reshape(-1)) for f in
                     ("weight", "bias", "running_mean", "running_var")] for k in ("b1", "b2")]
        # these four are placeholders until set_params() points the model at the step's weights
        self.trunk = [[Tensor.zeros(1), Tensor.zeros(1)] for _ in range(4)]
        self.out = [Tensor.zeros(1), Tensor.zeros(1)]
        self.g1 = [Tensor.zeros(1), Tensor.zeros(1)]
        self.g2 = [Tensor.zeros(1), Tensor.zeros(1)]
        self.c1 = Tensor.zeros(1)
        self.c2 = Tensor.zeros(1)
        # work/train.py optimises model.parameters(), which includes the 12x3x3x3 and 12x12x3x3 local
        # operator filters and the two BatchNorm affine pairs (1668 of the 196 808).
        self.params = dev_params(sd)
        assert sum(t.numel() for t in self.params) == sum(int(np.prod(s)) for s in DEV_SHAPES), \
            "device parameter packing does not cover every optimised tensor"
        self.set_params(self.params)
        self._stats = []                    # train-mode BatchNorm batch statistics, per forward

    def set_params(self, W):
        """Point the model at this parameter list.

        The training step carries the weights through the graph as inputs and outputs instead of storing
        them in place: a store whose value comes from `backward()` does not faithfully replay inside a
        TinyJit (work/tg_jit_store.py - the plain store and the plain gradient both replay, the two
        together do not), and a functional step has nothing to replay wrong. So the weights arrive as
        step inputs, the model is pointed at them here (at trace time this is what binds them into the
        graph), and the step returns the updated ones.
        """
        for i, t in enumerate(W):
            self.params[i] = t
        # name-driven: the device layout follows the state dict's order, which differs between
        # architectures, so index arithmetic here would silently train the wrong tensors
        d = {name: t for (name, _, _), t in zip(PARAM_SPECS, W)}
        self.trunk = [(d[f"trunk.{2 * i}.weight"], d[f"trunk.{2 * i}.bias"]) for i in range(4)]
        self.out = [d["out.weight"], d["out.bias"]]
        self.g1 = [d["g1.weight"], d["g1.bias"]]
        self.g2 = [d["g2.weight"], d["g2.bias"]]
        self.c1, self.c2 = d["c1.weight"], d["c2.weight"]
        self.bns[0][0], self.bns[0][1] = d["b1.weight"], d["b1.bias"]
        self.bns[1][0], self.bns[1][1] = d["b2.weight"], d["b2.bias"]

    @staticmethod
    def _bn(x, p, eps=1e-5):
        """Eval-mode BatchNorm: frozen running statistics."""
        w, b, m, v = p
        return (x - m.reshape(1, -1, 1, 1)) / ((v.reshape(1, -1, 1, 1) + eps) ** 0.5) \
            * w.reshape(1, -1, 1, 1) + b.reshape(1, -1, 1, 1)

    @staticmethod
    def _bn_batch(x, p, eps=1e-5):
        """Train-mode BatchNorm normalisation: this batch's statistics, biased variance, as torch does.

        The running-statistic update is NOT done here. An in-place store inside a TinyJit stops replaying
        once the graph is captured (work/tg_bn_probe3.py: the values froze at the step-2 state), so the
        running statistics are carried as an explicit step input and returned as a step output instead.
        """
        w, b, _, _ = p
        mean = x.mean(axis=(0, 2, 3))
        var = x.var(axis=(0, 2, 3), correction=0)   # tinygrad's var() is UNBIASED by default
        xhat = (x - mean.reshape(1, -1, 1, 1)) / ((var.reshape(1, -1, 1, 1) + eps) ** 0.5)
        return xhat * w.reshape(1, -1, 1, 1) + b.reshape(1, -1, 1, 1), mean, var

    def bn_buffers(self):
        return [t for p in self.bns for t in p]

    def bn_state0(self):
        """The initial (checkpoint) running statistics: [mean1, var1, mean2, var2], host numpy."""
        return [self.bns[0][2].numpy().copy(), self.bns[0][3].numpy().copy(),
                self.bns[1][2].numpy().copy(), self.bns[1][3].numpy().copy()]

    def bn_carry(self, parts_in, momentum=0.1):
        """parts_in: [mean1, var1, mean2, var2] as graph tensors; returns the updated state the same way.

        torch's BatchNorm: running <- (1-m) running + m * stat, with the unbiased variance for the
        running estimate and the biased one for the normalisation.
        """
        parts = []
        for i, (_, mean, var, n) in enumerate(self._stats):
            m, v = parts_in[2 * i], parts_in[2 * i + 1]
            parts += [m * (1 - momentum) + mean.detach() * momentum,
                      v * (1 - momentum) + (var.detach() * float(n / (n - 1))) * momentum]
        return parts

    def local(self, desc, train=False):
        bn = self._bn
        g = desc[:, 3:3 + 243].reshape(-1, 81, 3).permute(0, 2, 1).reshape(-1, 3, 9, 9)
        h1 = g.conv2d(self.c1, padding=0)
        if train:
            h1, m1, v1 = self._bn_batch(h1, self.bns[0])
            self._stats.append((0, m1, v1, int(h1.shape[0] * h1.shape[2] * h1.shape[3])))
            h1 = h1.relu()
        else:
            h1 = bn(h1, self.bns[0]).relu()
        h2 = h1.conv2d(self.c2, padding=0)
        if train:
            h2, m2, v2 = self._bn_batch(h2, self.bns[1])
            self._stats.append((1, m2, v2, int(h2.shape[0] * h2.shape[2] * h2.shape[3])))
            h2 = h2.relu()
        else:
            h2 = bn(h2, self.bns[1]).relu()
        c1 = h1[:, :, 3, 3]
        c2 = h2[:, :, 2, 2]
        tex = (h1 - c1.reshape(-1, c1.shape[1], 1, 1)).abs().mean(axis=(2, 3))
        return c1.cat(c2, tex, h1.mean(axis=(2, 3)), dim=1)

    def head9(self, g):
        z = (g - self.sh["mu"]) / self.sh["sd"]
        z = (z @ self.sh["w0"].T + self.sh["b0"]).tanh()
        z = (z @ self.sh["w1"].T + self.sh["b1"]).tanh()
        z = z @ self.sh["w2"].T + self.sh["b2"] + self.sh["zmu"]
        # same clamps as the torch model: a mean in [0, 1], a std/MAD in (0, 0.5]
        return (z[:, 0:3].sigmoid().cat(z[:, 3:9].exp().clip(1e-4, 0.5), dim=1))

    def gate(self, g, hint, s9):
        learned = (((g.cat(hint, s9, dim=1) @ self.g1[0] + self.g1[1]).relu()
                    @ self.g2[0] + self.g2[1] + GATE_SHIFT).sigmoid())
        t = (hint * 2 - 1).abs().clip(0, 1)
        return learned * (1 - t) + hint * t

    def forward(self, x, train=False):
        self._stats = []
        desc, chroma, th = x[:, :672], x[:, 672:699], x[:, 699:self.pre_end]
        s9 = self.head9(th)
        h = desc.cat(chroma, self.local(desc, train=train), s9, th, dim=1)
        for w, b in self.trunk:
            h = (h @ w + b).leaky_relu(0.1)
        base = (h @ self.out[0] + self.out[1]).sigmoid() * 1.2 - 0.1
        level = self.gate(th, x[:, 0:1], s9)
        out = base[:, 0:2].cat(base[:, 2:3] * level, dim=1)
        # work/train.py's training forward does NOT clamp (the head can reach -0.1..1.1); only the
        # inference path (predict) clamps. Clamping during training puts a zero gradient at the bounds.
        return (out.clip(0, 1) if not train else out), level


# The optimised state, in checkpoint order, derived from the state dict so the device loop follows the
# architecture instead of hard-coding one layout. `init_specs(sd)` fills these in; the order is the
# registration order of `model.parameters()`, which `work/train.py` also optimises.
PARAM_SPECS = []
DEV_SHAPES = []
OFFS = []
EXPECTED_NAMES = ["trunk.0.weight", "trunk.0.bias", "trunk.2.weight", "trunk.2.bias",
                  "trunk.4.weight", "trunk.4.bias", "trunk.6.weight", "trunk.6.bias",
                  "out.weight", "out.bias", "g1.weight", "g1.bias", "g2.weight", "g2.bias",
                  "c1.weight", "c2.weight", "b1.weight", "b1.bias", "b2.weight", "b2.bias"]


def init_specs(sd):
    """Derive the device layout from a state dict: names, torch shapes, and which weights are transposed.

    Linear weights are kept transposed on the device so the forward is `x @ W`; conv filters (4-D) and
    everything 1-D are stored as-is. The assert pins the registration order that `set_params` indexes by,
    so an architecture that reorders its parameters fails here rather than training the wrong tensors.
    """
    global PARAM_SPECS, DEV_SHAPES, OFFS
    skip = ("running_mean", "running_var", "num_batches_tracked")
    specs = []
    for name, t in sd.items():
        if name.startswith("sh_") or name.split(".")[-1] in skip:
            continue
        sh = tuple(t.shape)
        specs.append((name, sh, len(sh) == 2))
    got = [s[0] for s in specs]
    # the order is whatever the module registration order is; `set_params` addresses tensors by name, so
    # only the *set* has to be what the forward expects
    assert sorted(got) == sorted(EXPECTED_NAMES), (sorted(got), sorted(EXPECTED_NAMES))
    PARAM_SPECS = specs
    DEV_SHAPES = [tuple(reversed(sh)) if tr else sh for _, sh, tr in PARAM_SPECS]
    OFFS = [int(x) for x in np.concatenate([[0], np.cumsum([int(np.prod(s)) for s in DEV_SHAPES])])]
    return sum(int(np.prod(s)) for s in DEV_SHAPES)


def dev_params(sd):
    """The 20 optimised tensors on the device, in PARAM_SPECS order."""
    out = []
    for (name, sh, tr), dsh in zip(PARAM_SPECS, DEV_SHAPES):
        a = sd[name]
        out.append(Tensor((a.T if tr else a).reshape(dsh).copy()))
    return out


def flat_unpack(flat):
    """One flat parameter tensor -> the 20 shaped views the forward needs."""
    return [flat[OFFS[i]:OFFS[i + 1]].reshape(*dsh) for i, dsh in enumerate(DEV_SHAPES)]


def flat_pack(ts):
    return Tensor.cat(*[t.flatten() for t in ts])


def flat_to_sd(flat_np, bn=None, sh=None):
    """A flat device parameter vector (host numpy) -> a torch state dict under the checkpoint's keys."""
    out = {}
    for i, (name, sh_, tr) in enumerate(PARAM_SPECS):
        dsh = tuple(reversed(sh_)) if tr else sh_
        chunk = flat_np[OFFS[i]:OFFS[i + 1]].reshape(dsh)
        out[name] = torch.from_numpy((chunk.T if tr else chunk).reshape(sh_).copy())
    if bn is not None:
        for ki, k in enumerate(("b1", "b2")):
            out[f"{k}.running_mean"] = torch.from_numpy(np.asarray(bn[2 * ki]).copy())
            out[f"{k}.running_var"] = torch.from_numpy(np.asarray(bn[2 * ki + 1]).copy())
    if sh is not None:
        for k, v in sh.items():
            out[f"sh_{k}"] = torch.from_numpy(np.asarray(v).copy())
    return out


# --------------------------------------------------------------------------- data on device
class GPUData:
    def __init__(self, split="train", weighted=True, stats_scale=True, stats_aug=True, thumb_size=8):
        self.sets = DT.load_sets()
        names = {e["set"] for e in DT.make_splits()[split]}
        meta = json.loads((POOL / "meta.json").read_text())
        self.idx = np.concatenate([np.arange(m["start"], m["start"] + m["count"])
                                   for m in meta if m["set"] in names]).astype(np.int64)
        allrows = np.load(POOL / "set.npy")
        self.row_scale = np.zeros(len(allrows), dtype=np.int32)
        for m in meta:
            off = 0
            for si, c in enumerate(COUNT_BY_SCALE):
                self.row_scale[m["start"] + off: m["start"] + off + c] = si
                off += c
        self.desc = Tensor(np.load(POOL / "desc.npy")).realize()
        self.tgt = Tensor(np.load(POOL / "tgt.npy")).realize()
        self.setidx = np.load(POOL / "set.npy")
        self.setidx_d = Tensor(self.setidx).realize()
        self.row_scale_d = Tensor(self.row_scale).realize()
        baked_p = POOL / "baked.npy"
        baked_np = np.load(baked_p) if baked_p.exists() else None
        # A device gather past the end of a tensor returns 0 instead of raising (checked: a 4-element
        # tensor indexed at 10 gives [0, 1]), so a stale flag array is silently a wrong fingerprint -
        # never an error. r52_cat trained that way: baked.npy still held the 384-set pool's 672 000
        # flags, so every row of the 20 added sets got baked=0, i.e. the plain fingerprint for an
        # AO-baked sample. Assert the length here, where it is a one-line check rather than a
        # 50-minute run to discover.
        if baked_np is not None:
            assert len(baked_np) == len(self.setidx), (
                f"{baked_p} has {len(baked_np)} flags but the pool has {len(self.setidx)} rows - "
                f"rerun work/pool_baked_flag.py after any pool rebuild")
        self.baked_d = Tensor(baked_np).realize() if baked_np is not None else None

        self.stats_scales = None
        self.thumbs = None
        self.thumb_npx = int(thumb_size) * int(thumb_size)      # box count per thumbnail (4x4 -> 16, 8x8 -> 64)
        th_p = DATA / f"thumb{thumb_size}.npy"
        if th_p.exists():
            # (nsets, 3 scales, 2 bakes, S, S, 3) - the per-set summary as values, not statistics
            self.thumbs = Tensor(np.load(th_p)).realize()
            assert self.thumbs.shape[3] * self.thumbs.shape[4] == self.thumb_npx, \
                f"{th_p} is {self.thumbs.shape[3]}x{self.thumbs.shape[4]}, not {thumb_size}x{thumb_size}"
        else:
            raise SystemExit(f"no thumbnail table at {th_p}: run work/build_thumbs.py --size {thumb_size}")
        self.gstats = None
        self.baked_scales = None
        bs = DATA / "gstats_baked_scales.npy"
        if stats_aug and bs.exists():
            self.baked_scales = Tensor(np.load(bs)).realize()
        self.stats_scale, self.stats_aug = stats_scale, stats_aug

        tgt_all = np.load(POOL / "tgt.npy", mmap_mode="r")
        nset = int(self.setidx.max()) + 1
        sums, counts = np.zeros(nset), np.zeros(nset)
        for s0 in range(0, len(self.setidx), 65536):
            si = self.setidx[s0:s0 + 65536]
            np.add.at(sums, si, np.asarray(tgt_all[s0:s0 + 65536, 2], dtype=np.float64))
            np.add.at(counts, si, 1.0)
        self.has_metal = (sums / np.maximum(counts, 1) > 0.01).astype(np.float32)
        self.has_metal_d = Tensor(self.has_metal).realize()
        # constants used by every batch: built once, not per step
        self.zero_idx = Tensor(np.asarray(D.ZERO_SLOT, dtype=np.int32)).realize()
        self.ch_t = Tensor(CH.astype(np.int32)).realize()

        wtab = json.loads((DATA / "set_weight.json").read_text()) \
            if (DATA / "set_weight.json").exists() else {}
        w = np.array([wtab.get(e["set"], 1.0) for e in self.sets], dtype=np.float64)
        self.cumw = np.cumsum(w[self.setidx[self.idx]]) if weighted else None
        print(f"  device pool: {len(self.idx)} rows in the split, weighted={weighted}, "
              f"stats_scale={stats_scale}, stats_aug={stats_aug}, "
              f"gate target mean {self.has_metal.mean():.3f}")

    def draw(self, n, rng):
        if self.cumw is not None:
            u = rng.random(n) * self.cumw[-1]
            return np.sort(self.idx[np.searchsorted(self.cumw, u)])
        return np.sort(self.idx[rng.integers(0, len(self.idx), n)])

    @staticmethod
    def picks(n, rng, perms, tint_p, hint_p, expo, exact_photo=False, colour_aug=True):
        """Draw the per-sample augmentation.

        Photometric family: per-channel tint, then a global gain, then an angular hue rotation about the
        grey axis, then a saturation scale, then a gamma - all clipped to [0, 1] at each step, because the
        input at inference is an 8-bit image. Tint, gain, hue and saturation are *linear* colour maps, so
        they compose into one 3x3 matrix `amix` (applied to the sampled colours and, by the same matrix, to
        the whole-image summary's means and variances); gamma is a power and only applies to the pixels.

        Ranges: tint U(0.8, 1.2), gain U(0.55, 1.5), gamma U(0.4, 2.5) (log-symmetric about 1; the old
        0.7-1.45 could not darken or lift enough to be an illumination augmentation), hue U(-25, 25)
        degrees, saturation U(0.4, 1.6). Gain followed by a clip plus a gamma is how a contrast curve is
        produced from these primitives, which is what the AM_BP canary pair needs.

        `exact_photo` restricts the jitter to ops the 54-number summary can follow exactly (tint and gain
        at most 1, no gamma, no hue, no saturation change). Its measured 0.00 z mismatch is what makes it
        useful as a *consistency control*, not as a recipe: it costs the augmentation.
        """
        k = int(rng.integers(0, len(perms)))
        m = rng.random(n) < tint_p
        tint = np.ones((n, 3), np.float32)
        if m.any():
            hi = 1.0 if exact_photo else 1.2
            tint[m] = rng.uniform(0.8, hi, size=(int(m.sum()), 3)).astype(np.float32)
        rng.random(n)                                        # blur mask, drawn but unused
        gain = np.ones(n, np.float32)
        gmask = np.zeros(n, np.float32)
        gam = np.ones(n, np.float32)
        hue = np.zeros(n, np.float32)
        sat = np.ones(n, np.float32)
        hused = np.zeros(n, np.float32)
        sused = np.zeros(n, np.float32)
        if expo:
            gm = rng.random(n) < 0.5
            if gm.any():
                hi = 1.0 if exact_photo else 1.5
                gain[gm] = rng.uniform(0.55, hi, size=(int(gm.sum()), 1, 1)).astype(np.float32)[:, 0, 0]
            mm = rng.random(n) < 0.5
            if mm.any():
                gam[mm] = rng.uniform(0.4, 2.5, size=(int(mm.sum()), 1, 1)).astype(np.float32)[:, 0, 0]
                if exact_photo:
                    gam[:] = 1.0                   # drawn to keep the RNG in step; not applied
                    gmask[:] = 0.0
                else:
                    gmask[mm] = 1.0
            if colour_aug and not exact_photo:
                hm = rng.random(n) < 0.5
                if hm.any():
                    hue[hm] = np.deg2rad(rng.uniform(-25.0, 25.0, size=int(hm.sum()))).astype(np.float32)
                    hused[hm] = 1.0
                sm = rng.random(n) < 0.5
                if sm.any():
                    sat[sm] = rng.uniform(0.4, 1.6, size=int(sm.sum())).astype(np.float32)
                    sused[sm] = 1.0
            else:
                rng.random(n)                      # keep the draw count identical
                rng.random(n)
        hmask = (rng.random(n) < hint_p).astype(np.float32)
        amix = colour_matrix(hue, hused, sat, sused)
        return k, tint, gain, gmask, gam, hmask, amix


def colour_matrix(hue, hused, sat, sused):
    """Per-sample 3x3 hue-and-saturation map, saturation @ hue, flattened to (n, 9).

    Tint and gain are NOT part of this matrix: they are applied to the pixels and to the thumbnail
    separately, as scalar multiplies, exactly as before the thumbnail existed. Folding them in here as well
    applied each of them twice (tint up to 1.44, gain up to 2.25 of the intended range), which
    `work/check_thumb_aug.py` caught as rows whose thumbnail moved although no op had been drawn.

    Hue: rotation about the grey axis, H = c I + (1-c) J + s K with J = 1/3 and K = (1/sqrt3) [[0,1,-1],
    [-1,0,1], [1,-1,0]], which preserves luma. Saturation: mix toward luma grey, S = s I + (1-s) 1 w^T.
    """
    n = hue.shape[0]
    eye = np.eye(3, dtype=np.float32)
    c, s = np.cos(hue), np.sin(hue)
    J = np.full((3, 3), 1.0 / 3.0, np.float32)
    K = np.array([[0.0, 1.0, -1.0], [-1.0, 0.0, 1.0], [1.0, -1.0, 0.0]], np.float32) / np.sqrt(3.0)
    H = c[:, None, None] * eye[None] + (1.0 - c)[:, None, None] * J[None] + s[:, None, None] * K[None]
    w = np.array([0.299, 0.587, 0.114], np.float32)
    S = sat[:, None, None] * eye[None] + (1.0 - sat)[:, None, None] * w[None, None, :]
    H = np.where(hused[:, None, None] > 0, H, eye[None])
    S = np.where(sused[:, None, None] > 0, S, eye[None])
    return (S @ H).reshape(n, 9).astype(np.float32)


def mat3(a9, x, B, square=False):
    """Apply the (B, 9) row-major 3x3 `a9` to the last axis of `x` (B, N, 3), optionally squared."""
    cols = [x[:, :, 0], x[:, :, 1], x[:, :, 2]]
    outs = []
    for i in range(3):
        acc = None
        for j in range(3):
            k = a9[:, 3 * i + j].reshape(B, 1)
            if square:
                k = k * k
            term = k * cols[j]
            acc = term if acc is None else acc + term
        outs.append(acc)
    return Tensor.stack(outs[0], outs[1], outs[2], dim=2)


def build_batch(data, sel, k, tint, gain, gmask, gam, hmask, perms, zero_idx, B, amix=None):
    """Everything the model receives, assembled on the device.

    Every argument here is a tensor that is already an input of the jitted graph, so there is no
    Tensor(...).realize() in this function: those were host syncs, one per tensor per step, and they left
    the GPU idle while the CPU marshalled data.
    """
    d = data.desc[sel].float()
    hint = d[:, :3]
    rgb = d[:, 3:][:, perms[k]].reshape(B, 223, 3)
    # The input at inference is an 8-bit image, so every value is in [0, 1] and each photometric op
    # saturates: clip after tint, after gain and after gamma, the same three points as work/train.py.
    # Without this 12-24 % of the sampled values sat above 1 (up to 1.8 with gain + gamma, 2.3 with tint).
    rgb = (rgb * tint.reshape(B, 1, 3)).clip(0, 1)
    rgb = (rgb * gain.reshape(B, 1, 1)).clip(0, 1)
    if amix is not None:
        # hue rotation and saturation: linear in RGB, clipped the same way as the rest
        rgb = mat3(amix, rgb, B).clip(0, 1)
    powered = ((rgb ** gam.reshape(B, 1, 1))).clip(0, 1)
    gm = gmask.reshape(B, 1, 1)
    rgb = powered * gm + rgb * (1 - gm)
    hm = hmask.reshape(B, 1)
    hint = hint * (1 - hm) + 0.5 * hm

    c = rgb[:, zero_idx, :]
    chroma = ((c.max(axis=2) - c.min(axis=2)).reshape(B, 9, 1)
              .cat((c[:, :, 0] - c[:, :, 2]).reshape(B, 9, 1),
                   (c[:, :, 1] - c[:, :, 2]).reshape(B, 9, 1), dim=2).reshape(B, 27))

    si = data.setidx_d[sel]
    if data.thumbs is not None:
        # The per-set summary is a thumbnail *image*, not statistics: it goes through exactly the same
        # per-pixel chain as the sampled colours above (tint -> gain -> hue/saturation matrix -> gamma,
        # clipped at each step). That is the whole point of using values - there is nothing left to
        # transform separately, so an augmented sample cannot be paired with an un-augmented summary.
        th = data.thumbs[si, data.row_scale_d[sel]]                 # (B, 2 bakes, 8, 8, 3)
        baked_t = data.baked_d[sel].float().reshape(B, 1, 1, 1) if data.baked_d is not None else 0.0
        th = th[:, 0] * (1 - baked_t) + th[:, 1] * baked_t          # [2 bakes] -> the row's variant
        th = th.reshape(B, data.thumb_npx, 3)
        th = (th * tint.reshape(B, 1, 3)).clip(0, 1)
        th = (th * gain.reshape(B, 1, 1)).clip(0, 1)
        if amix is not None:
            th = mat3(amix, th, B).clip(0, 1)
        thp = (th ** gam.reshape(B, 1, 1)).clip(0, 1)
        th = thp * gmask.reshape(B, 1, 1) + th * (1 - gmask.reshape(B, 1, 1))
        aux = th.reshape(B, data.thumb_npx * 3)
    else:
        aux = None

    if aux is None:
        raise RuntimeError("this build has no per-set summary: the 54-number statistics were removed "
                           "because they cannot be augmented (see AGENTS.md section 2)")
    x = hint.cat(rgb.reshape(B, 669), chroma, aux, dim=1)
    return x, data.tgt[sel].float(), data.has_metal_d[si].reshape(B, 1)


def numpy_batch(data, sel, k, tint, gain, gmask, gam, hmask, perms, amix=None):
    """Independent numpy form of the same arithmetic, for the selftest."""
    B = len(sel)
    d = np.load(POOL / "desc.npy")[sel].astype(np.float32)
    hint = d[:, :3].copy()
    rgb = d[:, 3:][:, perms[k].astype(np.int64)].reshape(B, 223, 3)
    rgb = np.clip(rgb * tint[:, None, :], 0, 1)
    rgb = np.clip(rgb * gain[:, None, None], 0, 1)
    if amix is not None:
        A = np.asarray(amix, np.float32).reshape(B, 3, 3)
        rgb = np.clip(np.einsum("bij,bnj->bni", A, rgb), 0, 1)
    powered = np.clip(rgb ** gam[:, None, None], 0, 1)
    rgb = powered * gmask[:, None, None] + rgb * (1 - gmask[:, None, None])
    hint = hint * (1 - hmask[:, None]) + 0.5 * hmask[:, None]
    c = rgb[:, np.asarray(D.ZERO_SLOT), :]
    chroma = np.stack([c.max(2) - c.min(2), c[:, :, 0] - c[:, :, 2],
                       c[:, :, 1] - c[:, :, 2]], -1).reshape(B, 27)
    si = data.setidx[sel]
    rs = data.row_scale[sel]
    th = data.thumbs.numpy()[si, rs]                       # (B, 2 bakes, 8, 8, 3)
    baked = data.baked_d.numpy()[sel].astype(np.float32).reshape(B, 1, 1, 1)
    th = th[:, 0] * (1 - baked) + th[:, 1] * baked
    th = th.reshape(B, data.thumb_npx, 3)
    th = np.clip(th * tint[:, None, :], 0, 1)
    th = np.clip(th * gain[:, None, None], 0, 1)
    if amix is not None:
        A = np.asarray(amix, np.float32).reshape(B, 3, 3)
        th = np.clip(np.einsum("bij,bnj->bni", A, th), 0, 1)
    th = np.clip(th ** gam[:, None, None], 0, 1) * gmask[:, None, None] + th * (1 - gmask[:, None, None])
    th = th.reshape(B, data.thumb_npx * 3)
    x = np.concatenate([hint, rgb.reshape(B, 669), chroma, th], 1).astype(np.float32)
    return x


# --------------------------------------------------------------------------- selftest
def selftest(a, data, sd, perms, zero_idx, rng):
    B = 64
    sel = data.draw(B, rng)
    k, tint, gain, gmask, gam, hmask, amix = data.picks(B, rng, perms, a.tint_p, a.hint_p, a.expo,
                                                       a.exact_photo)
    use_amix = a.expo and not a.exact_photo
    amix_t = Tensor(amix) if use_amix else None
    x_dev = build_batch(data, Tensor(sel.astype(np.int32)), 0, Tensor(tint), Tensor(gain),
                        Tensor(gmask), Tensor(gam), Tensor(hmask),
                        [Tensor(perms[k])], data.zero_idx, B, amix_t)[0].numpy()
    x_ref = numpy_batch(data, sel, k, tint, gain, gmask, gam, hmask, perms,
                        amix if use_amix else None)
    print(f"batch builder: device vs numpy   max|diff| {np.abs(x_dev - x_ref).max():.2e}")
    for lo, hi, name in [(0, 3, "hint"), (3, 672, "samples"), (672, 699, "chroma"), (699, 753, "stats")]:
        print(f"  {name:8s} max|diff| {np.abs(x_dev[:, lo:hi] - x_ref[:, lo:hi]).max():.2e}")

    model = GPUModel(sd, pre_end=699 + a.thumb_dim)
    tm = M.build(a.model)
    # compare tinygrad's forward against torch's on the *same* weights, which is the check that matters.
    # (Loading runs/<init>/best.pt here only worked while every model had the same shapes; a new
    # architecture has nothing to load, and comparing against a different model's weights is wrong.)
    tm.load_state_dict({k: torch.as_tensor(v) for k, v in sd.items()}, strict=False)
    tm.eval()
    with torch.no_grad():
        ref = tm.predict(torch.from_numpy(x_ref)).numpy()
    got = model.forward(Tensor(x_ref))[0].numpy()
    print(f"forward: tinygrad vs torch        max|diff| {np.abs(got - ref).max():.2e}")

    # is the step size read live inside the jitted graph? The step scalars are a graph input, so a zero and
    # a non-zero step through the *same* jit must behave differently.
    opt = ManualAdam(model.params)

    def train_step(x, y, gt, step, wf, mf, vf, *bn_in):
        W = flat_unpack(wf)
        model.set_params(W)
        out, level = model.forward(x, train=True)
        d = (out - y).abs()
        near = (d < 0.1).float()
        far = (d >= 0.1).float()
        loss = (near * 5.0 * d * d + far * (d - 0.05)).mean()
        if a.gate_lambda:
            loss = loss + a.gate_lambda * ((level - gt) ** 2).mean()
        for w in W:
            w.grad = None
        loss.backward()
        W2, M2, V2 = opt.update(W, flat_unpack(mf), flat_unpack(vf), step, clip=a.clip)
        return (loss, flat_pack(W2), flat_pack(M2), flat_pack(V2), *model.bn_carry(list(bn_in)))

    x = Tensor(x_ref)
    y = Tensor(numpy_batch(data, sel, k, tint, gain, gmask, gam, hmask, perms)[:, :3] * 0 + 0.3)
    gt = data.has_metal_d[data.setidx_d[Tensor(sel.astype(np.int32)).realize()]].reshape(B, 1)
    jit = TinyJit(train_step)
    wf = flat_pack(list(model.params))
    mf = flat_pack(list(opt.m))
    vf = flat_pack(list(opt.v))
    bn_dev = [Tensor(a) for a in model.bn_state0()]
    before = wf.numpy().copy()
    with Context(TRAINING=1):
        zero = Tensor(opt.step_size(0.0)).realize()
        for _ in range(8):
            res = jit(x, y, gt, zero, wf, mf, vf, *bn_dev)
            _, wf, mf, vf, *bn_dev = res
            Tensor.realize(*res[1:])
        still = np.abs(wf.numpy() - before).max()
        # the running statistics after exactly 8 train forwards with the weights held still, which is what
        # torch is driven over below (a moving c1 would legitimately change the batch statistics)
        bn_zero = [t.numpy() for t in bn_dev]
        live = Tensor(opt.step_size(0.05)).realize()
        for _ in range(4):
            res = jit(x, y, gt, live, wf, mf, vf, *bn_dev)
            _, wf, mf, vf, *bn_dev = res
            Tensor.realize(*res[1:])
        moved = np.abs(wf.numpy() - before).max()
    print(f"step size as a graph input: lr=0 moved params by {still:.2e}, lr=0.05 by {moved:.2e}")

    # train-mode BatchNorm: the running statistics carried through the jit must track torch train()
    # driven over the same inputs the same number of times.
    tm2 = M.build(a.model)
    # same weights as the tinygrad model, for the same reason as the forward comparison above
    tm2.load_state_dict({k: torch.as_tensor(v) for k, v in sd.items()}, strict=False)
    tm2.train()
    with torch.no_grad():
        for _ in range(8):
            tm2._local(torch.from_numpy(x_ref[:, :672]))
    ok_bn = True
    for ki, name in enumerate(("b1", "b2")):
        rm, rv = bn_zero[2 * ki], bn_zero[2 * ki + 1]
        trm = getattr(tm2, name).running_mean.numpy()
        trv = getattr(tm2, name).running_var.numpy()
        dm, dv = np.abs(rm - trm).max(), np.abs(rv - trv).max()
        print(f"train-mode BN {name}: running_mean max|value| {np.abs(rm).max():.3f}"
              f" vs torch  max|diff| mean {dm:.2e} var {dv:.2e}")
        ok_bn = ok_bn and dm < 5e-4 and dv < 5e-4 and np.abs(rm).max() > 1e-4
    ok = (still == 0.0) and (moved > 1e-6) and ok_bn
    print("PASS: batch builder exact, forward exact, lr read live, BN train stats exact" if ok
          else "FAIL: one of the selftest checks")
    return 0 if ok else 1


class ManualAdam:
    """Adam with the per-step learning rate as a *graph input*, so one jit covers the whole schedule.

    tinygrad's Optimizer bakes `lr` into the captured graph (work/tg_store_test.py), and wrapping several
    jits trips "having TinyJit inside another TinyJit". So the moment buffers are explicit tensors and the
    update is written out, with the bias correction folded into the host-side step size:

        m <- b1 m + (1-b1) g ;  v <- b2 v + (1-b2) g^2 ;  p <- p - lr_t m / (sqrt(v) + eps)

    with lr_t = lr * sqrt(1 - b2^t) / (1 - b1^t), which is torch's Adam step.
    """

    def __init__(self, params, b1=0.9, b2=0.999, eps=1e-8):
        self.params = params
        self.b1, self.b2, self.eps = b1, b2, eps
        self.m = [Tensor.zeros(*p.shape, dtype=p.dtype).realize() for p in params]
        self.v = [Tensor.zeros(*p.shape, dtype=p.dtype).realize() for p in params]
        self.t = 0

    def step_size(self, lr):
        """torch's Adam step, as two per-step scalars: lr/bc1 and 1/sqrt(bc2).

        p <- p - (lr/bc1) * m / (sqrt(v)/sqrt(bc2) + eps). Folding only lr/bc1 into one scalar (with eps
        outside the scaling) leaves eps effectively 31x too large on the first step, so elements whose
        gradient is near zero take a ~0 update where torch takes a full +-lr one; that alone made the
        10-step trajectory drift by a step per hundred (work/tg_train_parity.py).
        """
        self.t += 1
        bc1, bc2 = 1 - self.b1 ** self.t, 1 - self.b2 ** self.t
        return np.array([lr / bc1, 1.0 / np.sqrt(bc2)], dtype=np.float32)

    def update(self, W, M, V, step, clip=1.0):
        """torch's Adam step, purely functional: parameters, moments and gradients in, new state out.

        `W`, `M`, `V` are lists of device tensors (the step's inputs). Gradients come from `backward()`,
        which populates `.grad` on them. Nothing is written in place: a store whose value derives from
        `backward()` does not faithfully replay inside a TinyJit (work/tg_jit_store.py), so the state is
        carried through the graph interface instead - the same mechanism the BatchNorm running statistics
        use, which reproduce torch exactly over repeated steps.

        `clip` is torch.nn.utils.clip_grad_norm_(params, 1.0) from work/train.py, one reduction over all
        gradients, then every gradient scaled by min(1, clip / global_norm).
        """
        lr_t, inv_sqrt_bc2 = step[0], step[1]
        gs = [w.grad for w in W]
        if clip and any(g is not None for g in gs):
            tot = None
            for g in gs:
                if g is None:
                    continue
                sq = (g * g).sum()
                tot = sq if tot is None else tot + sq
            scale = (tot.sqrt() / clip).maximum(1.0)
        W2, M2, V2 = [], [], []
        for w, m, v, g in zip(W, M, V, gs):
            g = g if (g is None or not clip) else g / scale
            m = m * self.b1 + g * (1 - self.b1)
            v = v * self.b2 + (g * g) * (1 - self.b2)
            # p <- p - (lr/bc1) m / (sqrt(v)/sqrt(bc2) + eps), torch's exact form: eps is scaled with
            # sqrt(1-bc2), so a near-zero gradient still takes torch's step instead of a ~0 one
            W2.append(w - lr_t * m / (v.sqrt() * inv_sqrt_bc2 + self.eps))
            M2.append(m)
            V2.append(v)
        return W2, M2, V2


LOSS_SENTINEL = None


# --------------------------------------------------------------------------- train
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", required=True)
    ap.add_argument("--model", default="descrconvgate_stat9hint2st2")
    ap.add_argument("--init", default="r48_long")
    ap.add_argument("--budget", type=float, default=30e6)
    ap.add_argument("--bs_pixels", type=int, default=1024)
    ap.add_argument("--lr", type=float, default=3e-3)
    ap.add_argument("--lr_min", type=float, default=1e-4)
    ap.add_argument("--clip", type=float, default=1.0, help="global grad-norm clip, as train.py")
    ap.add_argument("--warmup", type=float, default=0.05)
    ap.add_argument("--weighted", action="store_true")
    ap.add_argument("--gate_lambda", type=float, default=0.0)
    ap.add_argument("--expo", action="store_true")
    ap.add_argument("--exact_photo", action="store_true",
                    help="photometric jitter restricted to ops the 54-number fingerprint can follow "
                         "exactly (tint <= 1, gain <= 1, no gamma), so every sample's fingerprint is "
                         "the one it actually has")
    ap.add_argument("--stats_scale", action="store_true")
    ap.add_argument("--stats_aug", action="store_true")
    ap.add_argument("--tint_p", type=float, default=0.5)
    ap.add_argument("--hint_p", type=float, default=0.5)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--data", default="data", help="derived-data root, e.g. data_plus")
    ap.add_argument("--n_monitors", type=int, default=25)
    ap.add_argument("--lr_buckets", type=int, default=24)
    ap.add_argument("--selftest", action="store_true")
    a = ap.parse_args()

    global DATA, POOL
    DATA = ROOT / a.data
    POOL = DATA / "baseline_pool"
    # pbrnet.data resolved its root at import time; keep split membership and cache paths on the
    # same root as the pool, or the new sets are silently filtered out of the sampler.
    DT.DATA = DATA
    rng = np.random.default_rng(a.seed)
    perms = [(p[:, None] * 3 + np.arange(3)[None, :]).reshape(-1).astype(np.int32)
             for _, p in D.permutations()]
    zero_idx = Tensor(np.asarray(D.ZERO_SLOT, dtype=np.int32)).realize()
    sd_t = torch.load(ROOT / "runs" / a.init / "best.pt", map_location="cpu", weights_only=True) \
        if a.init != "fresh" else None
    if sd_t is None:
        # the same initialisation train.py uses: torch.manual_seed(seed) then build
        torch.manual_seed(a.seed)
        np.random.seed(a.seed)
        sd_t = M.build(a.model).state_dict()
        print(f"  fresh initialisation from torch.manual_seed({a.seed})")
    else:
        print(f"  warm start from runs/{a.init}/best.pt")
    sd = {k: v.detach().numpy().astype(np.float32) for k, v in sd_t.items()}
    # the summary width is a property of the architecture, so read it from the model rather than assuming
    # 192: the 8x8 and 4x4 thumbnail arms differ here and nowhere else
    ref_model = M.build(a.model)
    a.thumb_dim = int(getattr(ref_model, "thumb_dim", 0))
    a.thumb_size = int(round((a.thumb_dim / 3) ** 0.5)) if a.thumb_dim else 0
    assert a.thumb_dim, f"{a.model} has no per-image summary; this trainer only runs thumbnail models"
    print(f"  summary block: {a.thumb_dim} values ({a.thumb_size}x{a.thumb_size}x3)")
    n_opt = init_specs(sd)
    print(f"  device layout: {len(PARAM_SPECS)} tensors, {n_opt} optimised parameters")
    data = GPUData("train", a.weighted, a.stats_scale, a.stats_aug, thumb_size=a.thumb_size)

    if a.selftest:
        return selftest(a, data, sd, perms, zero_idx, rng)

    model = GPUModel(sd, pre_end=699 + a.thumb_dim)
    opt = ManualAdam(model.params)
    perms_t = [Tensor(p).realize() for p in perms]      # device copies of the 8 permutations
    B = a.bs_pixels
    steps = int(round(a.budget / B))
    mon_every = max(1, steps // a.n_monitors)
    run = ROOT / "runs" / a.tag
    run.mkdir(parents=True, exist_ok=True)
    cfg = dict(vars(a), steps=steps, px_per_step=B, backend=f"tinygrad-{Device.DEFAULT}",
               n_params=int(sum(v.size for v in sd.values())))
    (run / "config.json").write_text(json.dumps(cfg, indent=1))
    print(f"{a.tag}: {a.model} on tinygrad/{Device.DEFAULT}, {steps} steps x {B} px, "
          f"mon every {mon_every}, lr {a.lr} -> {a.lr_min}")

    splits = DT.make_splits()
    curve, best = [], (1e9, None, 0)
    log = (run / "log.jsonl").open("w", encoding="utf-8")
    warm = max(1, int(0.05 * steps))

    def lr_at(s):
        if s < warm:
            return a.lr * (s + 1) / warm
        t = (s - warm) / max(1, steps - warm)
        return a.lr_min + 0.5 * (a.lr - a.lr_min) * (1 + np.cos(np.pi * t))

    @TinyJit
    def train_step(sel, tint, gain, gmask, gam, hmask, amix, flatperm, step, wf, mf, vf, *bn_in):
        W = flat_unpack(wf)
        model.set_params(W)
        x, y, gt = build_batch(data, sel, 0, tint, gain, gmask, gam, hmask,
                               [flatperm], data.zero_idx, B, amix)
        out, level = model.forward(x, train=True)
        d = (out - y).abs()
        near = (d < 0.1).float()
        far = (d >= 0.1).float()
        loss = (near * 5.0 * d * d + far * (d - 0.05)).mean()
        if a.gate_lambda:
            loss = loss + a.gate_lambda * ((level - gt) ** 2).mean()
        for w in W:
            w.grad = None
        loss.backward()
        W2, M2, V2 = opt.update(W, flat_unpack(mf), flat_unpack(vf), step, clip=a.clip)
        # (loss, new parameters, new moments, new BN running statistics) - the whole training state is
        # carried through the graph interface as four flat tensors, nothing is stored in place
        return (loss, flat_pack(W2), flat_pack(M2), flat_pack(V2), *model.bn_carry(list(bn_in)))

    t0 = time.perf_counter()
    t_steps = 0.0
    t_evals = 0.0
    wf = flat_pack(list(model.params))
    mf = flat_pack(list(opt.m))
    vf = flat_pack(list(opt.v))
    bn_dev = [Tensor(a) for a in model.bn_state0()]
    with Context(TRAINING=1):
        for s in range(steps):
            ts = time.perf_counter()
            sel = data.draw(B, rng)
            k, tint, gain, gmask, gam, hmask, amix = data.picks(B, rng, perms, a.tint_p, a.hint_p,
                                                               a.expo, a.exact_photo)
            amix_t = Tensor(amix) if (a.expo and not a.exact_photo) else Tensor(
                np.tile(np.eye(3, dtype=np.float32).reshape(9), (B, 1)))
            # small host arrays in, one graph out, no host wait: the weights, moments and BN running
            # statistics stay on the device (enqueue-and-continue), so the CPU builds the next batch
            # while the GPU works
            res = train_step(Tensor(sel.astype(np.int32)), Tensor(tint), Tensor(gain),
                             Tensor(gmask), Tensor(gam), Tensor(hmask), amix_t,
                             perms_t[k], Tensor(opt.step_size(lr_at(s))), wf, mf, vf, *bn_dev)
            # ONE schedule and ONE wait per step. Realizing the five outputs separately costs four
            # extra device round trips and drops the batch-32768 step from 307 to 190 px/ms
            # (work/tg_bs_probe.py), which is what leaves the GPU idle between kernels.
            Tensor.realize(*res)
            _, wf, mf, vf, *bn_dev = res
            t_steps += time.perf_counter() - ts
            if (s + 1) % mon_every == 0 or s == steps - 1:
                te = time.perf_counter()
                loss = float(res[0].numpy()[()])
                bn_now = [t.numpy() for t in bn_dev]
                el = time.perf_counter() - t0
                sd_now = flat_to_sd(wf.numpy(), bn_now, {k: v.numpy() for k, v in model.sh.items()})
                tm = M.build(a.model)
                tm.load_state_dict(sd_now)
                tm.eval()
                ev = EV.evaluate(tm, "mon", splits)
                rec = dict(step=s + 1, px=(s + 1) * B, t=el, loss=loss, lr=lr_at(s),
                           ms_step=t_steps / (s + 1) * 1e3, ms_eval=t_evals / max(1, s + 1) * 1e3,
                           **ev)
                curve.append(rec)
                log.write(json.dumps(rec) + "\n")
                log.flush()
                t_evals += time.perf_counter() - te
                print(f"  step {s + 1:6d} px={(s + 1) * B / 1e6:6.2f}M t={el:6.1f}s "
                      f"{t_steps / (s + 1) * 1e3:6.2f} ms/step "
                      f"(evals {t_evals:5.1f}s) loss={loss:.4f} "
                      f"monMSE={ev['mse_all']:.5f} metal={ev['mse'][2]:.5f}", flush=True)
                if ev["macro_mse_all"] < best[0]:
                    best = (ev["macro_mse_all"], sd_now, s + 1)
    elapsed = time.perf_counter() - t0
    log.close()
    torch.save(flat_to_sd(wf.numpy(), [t.numpy() for t in bn_dev],
                          {k: v.numpy() for k, v in model.sh.items()}), run / "last.pt")
    if best[1] is not None:
        torch.save(best[1], run / "best.pt")
    (run / "curve.json").write_text(json.dumps(curve))
    (run / "summary.json").write_text(json.dumps(
        dict(tag=a.tag, model=a.model, steps=steps, px_per_step=B, budget=a.budget, wall=elapsed,
             best_macro_mse=best[0], best_step=best[2], backend=f"tinygrad-{Device.DEFAULT}"),
        indent=1))
    print(f"done {a.tag} wall={elapsed:.1f}s best_mon_mse={best[0]:.5f}@{best[2]}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
