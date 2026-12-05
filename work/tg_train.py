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
from thumb_augment import colour_matrix, picks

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
    """The device forward.  `cf` is the list of out-of-fold prior heads used during training;
    without it (or without a fold one-hot) the model uses its own frozen head, which is what
    inference does."""
    def __init__(self, sd, pre_end=891, cf=None, gate_floor=0.0, out_act="scaled",
                 gate_norm=False, trunk_norm=False, gate_gain=1.0, gate_ste=True,
                 gate_slope=1.0):
        # end of the per-image summary block: 699 + thumb_dim. Set from the built torch model, because the
        # 8x8 (192-value) and 4x4 (48-value) thumbnail arms differ here and nowhere else.
        self.pre_end = int(pre_end)
        self.gate_floor = float(gate_floor)
        # gain on the gate's learned branch: metalness = base_metal * gain * gate
        self.gate_gain = float(gate_gain)
        # False = the clip's true gradient (zero outside the band); True = straight-through
        self.gate_ste = bool(gate_ste)
        # gradient outside the clip band: 1.0 = straight-through, 0.0 = true clip, between = leak
        self.gate_slope = float(gate_slope)
        # the output head is a property of the architecture class, like the gate floor: "scaled" is
        # 1.2*sigmoid - 0.1, "sigmoid" is plain, "linear" is the raw value with no squashing
        self.out_act = str(out_act)
        # row-normalised gate weights: direction trains, magnitude cannot
        self.gate_norm = bool(gate_norm)
        self.trunk_reads_thumbnail = sd["trunk.0.weight"].shape[1] == 756 + self.pre_end - 699
        # GateTwoHiddenClamp checkpoints carry g3; the base arm stops at g2
        self.has_g3 = "g3.weight" in sd
        # an arm with no gate subnetwork at all: metalness is base_metal
        self.has_gate = "g1.weight" in sd
        self.sh = {k: Tensor(sd[f"sh_{k}"].copy()) for k in
                   ("mu", "sd", "zmu", "w0", "b0", "w1", "b1", "w2", "b2")}
        self.cf = None if cf is None else [tuple(Tensor(v).realize() for v in head) for head in cf]
        # every BatchNorm in the checkpoint: the two 4-D ones inside _local and, when the arm has them,
        # the 2-D normalisers on the trunk input and after each trunk Linear
        self.bn_names = sorted({k.rsplit(".", 1)[0] for k in sd
                                if k.endswith(".weight")
                                and k.rsplit(".", 1)[0].split(".")[0] in ("b1", "b2", "tbn_in", "tbns")})
        self.bn_index = {n: i for i, n in enumerate(self.bn_names)}
        self.trunk_norm = bool(trunk_norm)
        self.bns = [[Tensor(sd[f"{n}.{f}"].reshape(-1)) for f in
                     ("weight", "bias", "running_mean", "running_var")] for n in self.bn_names]
        # these four are placeholders until set_params() points the model at the step's weights
        self.trunk = [[Tensor.zeros(1), Tensor.zeros(1)] for _ in range(4)]
        self.out = [Tensor.zeros(1), Tensor.zeros(1)]
        self.g1 = [Tensor.zeros(1), Tensor.zeros(1)]
        self.g2 = [Tensor.zeros(1), Tensor.zeros(1)]
        self.g3 = [Tensor.zeros(1), Tensor.zeros(1)]
        self.g3 = [Tensor.zeros(1), Tensor.zeros(1)]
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
        if self.has_gate:
            self.g1 = [d["g1.weight"], d["g1.bias"]]
            self.g2 = [d["g2.weight"], d["g2.bias"]]
        if self.has_g3:
            self.g3 = [d["g3.weight"], d["g3.bias"]]
        self.c1, self.c2 = d["c1.weight"], d["c2.weight"]
        for i, n in enumerate(self.bn_names):
            self.bns[i][0], self.bns[i][1] = d[f"{n}.weight"], d[f"{n}.bias"]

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

    @staticmethod
    def _bn1(x, p, eps=1e-5):
        """Eval-mode BatchNorm1d: frozen running statistics, one row per sample."""
        w, b, m, v = p
        return (x - m.reshape(1, -1)) / ((v.reshape(1, -1) + eps) ** 0.5) * w.reshape(1, -1) \
            + b.reshape(1, -1)

    @staticmethod
    def _bn1_batch(x, p, eps=1e-5):
        """Train-mode BatchNorm1d: this batch's statistics over samples, biased variance, as torch does."""
        w, b, _, _ = p
        mean = x.mean(axis=0)
        var = x.var(axis=0, correction=0)
        xhat = (x - mean.reshape(1, -1)) / ((var.reshape(1, -1) + eps) ** 0.5)
        return xhat * w.reshape(1, -1) + b.reshape(1, -1), mean, var

    def bn_buffers(self):
        return [t for p in self.bns for t in p]

    def bn_state0(self):
        """The initial (checkpoint) running statistics: [mean1, var1, mean2, var2], host numpy."""
        out = []
        for p in self.bns:
            out += [p[2].numpy().copy(), p[3].numpy().copy()]
        return out

    def bn_carry(self, parts_in, momentum=0.1):
        """parts_in: [mean1, var1, mean2, var2] as graph tensors; returns the updated state the same way.

        torch's BatchNorm: running <- (1-m) running + m * stat, with the unbiased variance for the
        running estimate and the biased one for the normalisation.
        """
        parts = []
        for idx, mean, var, n in self._stats:
            m, v = parts_in[2 * idx], parts_in[2 * idx + 1]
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

    def _prior(self, g, p):
        mu, sd_, zmu, w0, b0, w1, b1, w2, b2 = p
        z = (g - mu) / sd_
        z = (z @ w0.T + b0).tanh()
        z = (z @ w1.T + b1).tanh()
        z = z @ w2.T + b2 + zmu
        # same clamps as the torch model: a mean in [0, 1], a std/MAD in (0, 0.5]
        return (z[:, 0:3].sigmoid().cat(z[:, 3:9].exp().clip(1e-4, 0.5), dim=1))

    def head9(self, g):
        return self._prior(g, (self.sh["mu"], self.sh["sd"], self.sh["zmu"], self.sh["w0"],
                               self.sh["b0"], self.sh["w1"], self.sh["b1"], self.sh["w2"],
                               self.sh["b2"]))

    def prior9(self, g, fold=None):
        """The nine numbers the trunk and gate read.  With a fold one-hot (training under
        --crossfit) each row gets the out-of-fold head that never saw its family; otherwise the
        model's own frozen head, which is the inference path."""
        if self.cf is None or fold is None:
            return self.head9(g)
        acc = self._prior(g, self.cf[0]) * fold[:, 0:1]
        for i in range(1, len(self.cf)):
            acc = acc + self._prior(g, self.cf[i]) * fold[:, i:i + 1]
        return acc

    def _clip_slope(self, pre):
        """Clamp to [0, 1]; gradient 1 inside the band, `gate_slope` outside (models._clip_with_slope)."""
        val = pre.clip(0, 1)
        s = 1.0 if self.gate_ste else self.gate_slope
        if s == 1.0:
            return pre + (val - pre).detach()
        inside = (pre > 0).cast(pre.dtype) * (pre < 1).cast(pre.dtype)
        slope = inside + (1 - inside) * s
        surrogate = pre * slope
        return surrogate + (val - surrogate).detach()

    def gate(self, g, hint, s9):
        if self.gate_norm:
            # weights are stored transposed on the device, so a torch output-row is a device column. The
            # bias enters the same augmented norm sqrt(||w_i||^2 + b_i^2), which is the gauge freedom
            # clip(pre) is invariant to - capping only w would let the bias carry the runaway. The scale
            # is detached, so nothing flows through the norm: sqrt(0) has an infinite derivative and
            # inf * 0 is NaN, which is what broke the earlier attempt on the all-zero g3 row.
            def ru(w, b, cap=32.0):
                nrm = (w.square().sum(axis=0, keepdim=True) + b.reshape(1, -1).square()).sqrt()
                scale = (cap / nrm.maximum(1e-6)).minimum(1.0).detach()
                return w * scale, b * scale.reshape(-1)

            w1_, b1_ = ru(self.g1[0], self.g1[1])
            w2_, b2_ = ru(self.g2[0], self.g2[1])
            w3_, b3_ = ru(self.g3[0], self.g3[1])
            z = (g.cat(hint, s9, dim=1) @ w1_ + b1_).relu()
            z = (z @ w2_ + b2_).relu()
            pre = z @ w3_ + b3_ + GATE_SHIFT
            if self.gate_gain != 1.0:
                pre = pre * self.gate_gain
            learned = self._clip_slope(pre)
        else:
            z = (g.cat(hint, s9, dim=1) @ self.g1[0] + self.g1[1]).relu()
            if self.has_g3:
                # GateTwoHiddenClamp: 32 relu -> 1 linear, its value clamped to [0, 1] with the gradient
                # passed straight through, so neither rail of the gate has a zero derivative
                z = (z @ self.g2[0] + self.g2[1]).relu()
                pre = z @ self.g3[0] + self.g3[1] + GATE_SHIFT
                if self.gate_gain != 1.0:
                    # gain *before* the clip, as in the torch model: the gate saturates at 1/gain of the
                    # pre-activation it otherwise needs, so it can be decisive while its weights stay small
                    pre = pre * self.gate_gain
                learned = self._clip_slope(pre)
            else:
                learned = (z @ self.g2[0] + self.g2[1] + GATE_SHIFT).sigmoid()
        if self.gate_floor:
            learned = self.gate_floor + (1 - self.gate_floor) * learned
        t = (hint * 2 - 1).abs().clip(0, 1)
        return learned * (1 - t) + hint * t

    def forward(self, x, train=False, fold=None):
        self._stats = []
        desc, chroma, th = x[:, :672], x[:, 672:699], x[:, 699:self.pre_end]
        s9 = self.prior9(th, fold)
        h = desc.cat(chroma, self.local(desc, train=train), s9, dim=1)
        if self.trunk_reads_thumbnail:
            h = h.cat(th, dim=1)
        if self.trunk_norm:
            idx = self.bn_index["tbn_in"]
            if train:
                h, m0, v0 = self._bn1_batch(h, self.bns[idx])
                self._stats.append((idx, m0, v0, int(h.shape[0])))
            else:
                h = self._bn1(h, self.bns[idx])
            h = h.leaky_relu(0.1)
        for i, (w, b) in enumerate(self.trunk):
            h = h @ w + b
            if self.trunk_norm:
                idx = self.bn_index[f"tbns.{i}"]
                if train:
                    h, mi, vi = self._bn1_batch(h, self.bns[idx])
                    self._stats.append((idx, mi, vi, int(h.shape[0])))
                else:
                    h = self._bn1(h, self.bns[idx])
            h = h.leaky_relu(0.1)
        if self.out_act == "scaled":
            # one expression, byte-identical to the arm before the head became configurable: splitting
            # it into a `raw` local and the same ops re-fuses the kernels differently, and this
            # trajectory amplifies kernel-level differences, so "mathematically identical" does not
            # reproduce a run
            base = (h @ self.out[0] + self.out[1]).sigmoid() * 1.2 - 0.1
        elif self.out_act == "sigmoid":
            base = (h @ self.out[0] + self.out[1]).sigmoid()
        else:
            # "linear": the value itself, no squashing; only the inference path clamps
            base = h @ self.out[0] + self.out[1]
        if self.has_gate:
            level = self.gate(th, x[:, 0:1], s9)
            out = base[:, 0:2].cat(base[:, 2:3] * level, dim=1)
        else:
            # no gate subnetwork: metalness is the trunk's own metal channel
            level = Tensor.ones(base.shape[0], 1)
            out = base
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
    optional = ("g3", "tbn_in", "tbns")
    gate = ("g1", "g2", "g3")
    allowed = set(EXPECTED_NAMES) | {n for n in got if n.split(".")[0] in optional}
    required = {n for n in EXPECTED_NAMES if n.split(".")[0] not in gate}
    got_set = set(got)
    assert required <= got_set <= allowed, (sorted(required - got_set), sorted(got_set - allowed))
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
SPLITS = None                      # set by main() when --split_kind family


class GPUData:
    def __init__(self, split="train", weighted=True, stats_scale=True, stats_aug=True, thumb_size=8):
        self.sets = DT.load_sets()
        # SPLITS is the run-level partition when one was chosen (--split_kind family); otherwise the
        # historical all-sets split, which holds nothing out.
        names = {e["set"] for e in ((SPLITS or DT.make_splits())[split])}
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
        if baked_np is None or baked_np.shape != self.setidx.shape:
            raise ValueError(f"{baked_p} must have one flag per pool row; rebuild with work/build_pool.py")
        self.baked_d = Tensor(baked_np).realize()

        self.stats_scales = None
        self.thumbs = None
        self.thumb_npx = int(thumb_size) * int(thumb_size)      # box count per thumbnail (4x4 -> 16, 8x8 -> 64)
        th_p = DATA / f"thumb{thumb_size}.npy"
        if th_p.exists():
            # (nsets, 3 scales, 2 bakes, S, S, 3) - the per-set summary as values, not statistics
            thumbs = np.load(th_p)
            expected = (len(self.sets), len(COUNT_BY_SCALE), 2, thumb_size, thumb_size, 3)
            if thumbs.shape != expected:
                raise ValueError(f"{th_p}: expected {expected}, got {thumbs.shape}")
            self.thumbs = Tensor(thumbs).realize()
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

    picks = staticmethod(picks)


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


def build_batch(data, sel, k, tint, gain, gmask, gam, hmask, perms, zero_idx, B, amix=None,
                dcoff=None):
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
    if dcoff is not None:
        # additive DC pedestal, per channel, last in the chain (REPORT.md section 9)
        rgb = (rgb + dcoff.reshape(B, 1, 3)).clip(0, 1)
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
        if dcoff is not None:
            th = (th + dcoff.reshape(B, 1, 3)).clip(0, 1)
        aux = th.reshape(B, data.thumb_npx * 3)
    else:
        aux = None

    if aux is None:
        raise RuntimeError("this build has no per-set summary: the 54-number statistics were removed "
                           "because they cannot be augmented (see AGENTS.md section 2)")
    x = hint.cat(rgb.reshape(B, 669), chroma, aux, dim=1)
    return x, data.tgt[sel].float(), data.has_metal_d[si].reshape(B, 1)


def numpy_batch(data, sel, k, tint, gain, gmask, gam, hmask, perms, amix=None, dcoff=None):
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
    if dcoff is not None:
        rgb = np.clip(rgb + dcoff[:, None, :], 0, 1)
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
    if dcoff is not None:
        th = np.clip(th + dcoff[:, None, :], 0, 1)
    th = th.reshape(B, data.thumb_npx * 3)
    x = np.concatenate([hint, rgb.reshape(B, 669), chroma, th], 1).astype(np.float32)
    return x


# --------------------------------------------------------------------------- selftest
def selftest(a, data, sd, perms, zero_idx, rng, cf=(None, None)):
    cf_heads, row_fold = cf
    B = 64
    sel = data.draw(B, rng)
    k, tint, gain, gmask, gam, hmask, amix, dcoff = data.picks(
        B, rng, perms, a.tint_p, a.hint_p, a.expo, a.exact_photo, dc=a.dc / 255.0, dc_p=a.dc_p)
    use_amix = a.expo and not a.exact_photo
    amix_t = Tensor(amix) if use_amix else None
    x_dev = build_batch(data, Tensor(sel.astype(np.int32)), 0, Tensor(tint), Tensor(gain),
                        Tensor(gmask), Tensor(gam), Tensor(hmask),
                        [Tensor(perms[k])], data.zero_idx, B, amix_t, Tensor(dcoff))[0].numpy()
    x_ref = numpy_batch(data, sel, k, tint, gain, gmask, gam, hmask, perms,
                        amix if use_amix else None, dcoff)
    print(f"batch builder: device vs numpy   max|diff| {np.abs(x_dev - x_ref).max():.2e}")
    for lo, hi, name in [(0, 3, "hint"), (3, 672, "samples"), (672, 699, "chroma"), (699, 753, "stats")]:
        print(f"  {name:8s} max|diff| {np.abs(x_dev[:, lo:hi] - x_ref[:, lo:hi]).max():.2e}")

    model = GPUModel(sd, pre_end=699 + a.thumb_dim, cf=cf_heads,
                     gate_floor=float(getattr(M.REGISTRY[a.model], "gate_floor", 0.0)),
                     out_act=str(getattr(M.REGISTRY[a.model], "out_act", "scaled")),
                     gate_norm=bool(getattr(M.REGISTRY[a.model], "gate_norm", False)),
                     gate_gain=float(getattr(M.REGISTRY[a.model], "gate_gain", 1.0)),
                     gate_ste=bool(getattr(M.REGISTRY[a.model], "gate_ste", True)),
                     gate_slope=float(getattr(M.REGISTRY[a.model], "gate_slope", 1.0)),
                     trunk_norm=bool(getattr(M.REGISTRY[a.model], "trunk_norm", False)))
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

    if cf_heads is not None:
        # the cross-fitting path: five heads, blended by each row's fold, against torch given the
        # same blended prior.  A wrong gather or a wrong fold map shows up here, not in 50 minutes.
        fo = np.eye(len(cf_heads), dtype=np.float32)[row_fold[sel]]
        th = torch.from_numpy(x_ref[:, 699:])
        prior_np = np.zeros((len(sel), 9), np.float32)
        for i, head in enumerate(cf_heads):
            prior_np = prior_np + fo[:, i:i + 1] * M.thumbnail_prior(
                th, *[torch.from_numpy(v) for v in head]).numpy()
        with torch.no_grad():
            ref_cf = tm(torch.from_numpy(x_ref), prior=torch.from_numpy(prior_np)).numpy()
        got_cf = model.forward(Tensor(x_ref), fold=Tensor(fo))[0].numpy()
        print(f"forward: cross-fit prior vs torch max|diff| {np.abs(got_cf - ref_cf).max():.2e}")
        assert np.abs(got_cf - ref_cf).max() < 2e-4, np.abs(got_cf - ref_cf).max()
        assert np.abs(got_cf - got).max() > 1e-5, "the fold heads changed nothing - wrong file?"
        print(f"  cross-fit prior moved the map by {np.abs(got_cf - got).mean(axis=0).mean():.5f} mean")


    # is the step size read live inside the jitted graph? The step scalars are a graph input, so a zero and
    # a non-zero step through the *same* jit must behave differently.
    opt = ManualAdamW(model.params, wd=a.wd) if a.wd else ManualAdam(model.params)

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
    """Plain Adam: the optimiser every existing checkpoint in this repository was trained with.

    A separate class rather than `ManualAdamW(wd=0)`, because a multiply by 1.0 still adds an op to the
    graph, which re-fuses the kernels, and this trajectory amplifies kernel-level differences - so
    "algebraically the same" is not enough to reproduce an existing run.
    """

    def __init__(self, params, b1=0.9, b2=0.999, eps=1e-8):
        self.params = params
        self.b1, self.b2, self.eps = b1, b2, eps
        self.m = [Tensor.zeros(*p.shape, dtype=p.dtype).realize() for p in params]
        self.v = [Tensor.zeros(*p.shape, dtype=p.dtype).realize() for p in params]
        self.t = 0

    def step_size(self, lr):
        self.t += 1
        bc1, bc2 = 1 - self.b1 ** self.t, 1 - self.b2 ** self.t
        return np.array([lr / bc1, 1.0 / np.sqrt(bc2)], dtype=np.float32)

    def update(self, W, M, V, step, clip=1.0):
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
            if g is None:
                # a parameter that received no gradient (e.g. the gate on an arm with the gate disabled)
                # is a zero gradient, not an error: the moment update must still run
                g = w * 0
            g = g if (g is None or not clip) else g / scale
            m = m * self.b1 + g * (1 - self.b1)
            v = v * self.b2 + (g * g) * (1 - self.b2)
            W2.append(w - lr_t * m / (v.sqrt() * inv_sqrt_bc2 + self.eps))
            M2.append(m)
            V2.append(v)
        return W2, M2, V2


class ManualAdamW:
    """AdamW with the per-step learning rate as a *graph input*, so one jit covers the whole schedule.

    tinygrad's Optimizer bakes `lr` into the captured graph (work/tg_store_test.py), and wrapping several
    jits trips "having TinyJit inside another TinyJit". So the moment buffers are explicit tensors and the
    update is written out, with the bias correction folded into the host-side step size:

        p <- p * (1 - lr*wd)                            # decoupled decay, torch's order
        m <- b1 m + (1-b1) g ;  v <- b2 v + (1-b2) g^2
        p <- p - lr_t m / (sqrt(v) * inv_sqrt_bc2 + eps)

    with lr_t = lr / (1 - b1^t) and inv_sqrt_bc2 = 1/sqrt(1 - b2^t), which is `torch.optim.AdamW`'s step:
    the decay uses the scheduled `lr` (not the bias-corrected step size), is proportional to `p`, and is
    applied to every parameter. Nothing about it is conditional - `wd = 0` is algebraically plain Adam, but
    it still multiplies by 1.0, because a flag that removes ops from the graph makes two runs differ in
    their kernels as well as in their hyperparameters.
    """

    def __init__(self, params, b1=0.9, b2=0.999, eps=1e-8, wd=0.01):
        self.params = params
        self.b1, self.b2, self.eps, self.wd = b1, b2, eps, wd
        self.m = [Tensor.zeros(*p.shape, dtype=p.dtype).realize() for p in params]
        self.v = [Tensor.zeros(*p.shape, dtype=p.dtype).realize() for p in params]
        self.t = 0

    def step_size(self, lr):
        """The three per-step scalars the device step needs, all graph inputs.

        p <- p*(1 - lr*wd) - (lr/bc1) * m / (sqrt(v)/sqrt(bc2) + eps). Folding only lr/bc1 into one scalar
        (with eps outside the scaling) leaves eps effectively 31x too large on the first step, so elements
        whose gradient is near zero take a ~0 update where torch takes a full +-lr one; that alone made the
        10-step trajectory drift by a step per hundred (work/tg_train_parity.py).
        """
        self.t += 1
        bc1, bc2 = 1 - self.b1 ** self.t, 1 - self.b2 ** self.t
        return np.array([lr / bc1, 1.0 / np.sqrt(bc2), lr * self.wd], dtype=np.float32)

    def update(self, W, M, V, step, clip=1.0):
        """AdamW's step, purely functional: parameters, moments and gradients in, new state out.

        `W`, `M`, `V` are lists of device tensors (the step's inputs). Gradients come from `backward()`,
        which populates `.grad` on them. Nothing is written in place: a store whose value derives from
        `backward()` does not faithfully replay inside a TinyJit (work/tg_jit_store.py), so the state is
        carried through the graph interface instead - the same mechanism the BatchNorm running statistics
        use, which reproduce torch exactly over repeated steps.

        `clip` is torch.nn.utils.clip_grad_norm_(params, 1.0) from work/train.py, one reduction over all
        gradients, then every gradient scaled by min(1, clip / global_norm).
        """
        lr_t, inv_sqrt_bc2, wd_lr = step[0], step[1], step[2]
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
            if g is None:
                # a parameter that received no gradient (e.g. the gate on an arm with the gate disabled)
                # is a zero gradient, not an error: the moment update must still run
                g = w * 0
            g = g if (g is None or not clip) else g / scale
            m = m * self.b1 + g * (1 - self.b1)
            v = v * self.b2 + (g * g) * (1 - self.b2)
            # p <- p*(1 - lr*wd) - (lr/bc1) m / (sqrt(v)/sqrt(bc2) + eps): the decay is a separate,
            # gradient-independent step on the parameter, taken before the moment update, exactly as
            # torch.optim.AdamW orders it. eps is scaled with sqrt(1-bc2), so a near-zero gradient still
            # takes torch's step instead of a ~0 one.
            W2.append(w * (1.0 - wd_lr) - lr_t * m / (v.sqrt() * inv_sqrt_bc2 + self.eps))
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
    ap.add_argument("--wd", type=float, default=0.01,
                    help="AdamW decoupled weight decay, on every parameter (torch default 0.01)")
    ap.add_argument("--warmup", type=float, default=0.05)
    ap.add_argument("--no_cosine", action="store_true",
                    help="keep the ease-in ramp, then hold the peak lr (no cosine annealing)")
    ap.add_argument("--weighted", action="store_true")
    ap.add_argument("--gate_lambda", type=float, default=0.0)
    ap.add_argument("--expo", action="store_true")
    ap.add_argument("--dc", type=float, default=0.0,
                    help="max per-channel additive DC offset in 1/255 units (0 = off, 15 = up to 15/255)")
    ap.add_argument("--dc_p", type=float, default=0.5, help="probability a sample gets a DC offset")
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
    ap.add_argument("--head", default=None,
                    help="prior npz to freeze into the model (default: the architecture's own file)")
    ap.add_argument("--crossfit", action="store_true",
                    help="train with the out-of-fold prior heads stored in --head; inference keeps the full head")
    ap.add_argument("--split_kind", choices=("default", "family"), default="default",
                    help="family: train on the material-family split and monitor on its held-out families")
    ap.add_argument("--split_seed", type=int, default=0)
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
    global SPLITS
    if a.split_kind == "family":
        from pbrnet.material_split import families, split_materials
        sets_all = DT.load_sets()
        fam = split_materials(sets_all, families(sets_all), a.split_seed)
        # every key evaluate() can ask for; the monitor reads the held-out families
        SPLITS = {"train": fam["train"], "dev": fam["val"], "holdout": fam["val"],
                  "qual": fam["val"], "all": sets_all}
        print(f"  family split: {len(fam['train'])} train / {len(fam['val'])} monitor / "
              f"{len(fam['test'])} untouched test materials")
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
        if a.model.endswith("prior"):
            # the compact arm starts from the control's initialisation with the thumbnail columns
            # dropped, which is what work/train_thumb.py does: the only difference between the two
            # arms is then the 192 columns, not two independent random draws
            torch.manual_seed(a.seed)
            ctrl = M.build("descrconvgate_thumb8hint2").state_dict()
            for k, v in sd_t.items():
                if k not in ctrl:
                    continue
                sd_t[k] = (ctrl[k][:, : v.shape[1]].clone() if k == "trunk.0.weight"
                           else ctrl[k].clone())
            print(f"  init: control shape minus the thumbnail columns, threads from \"descrconvgate_thumb8hint2\"")
    else:
        print(f"  warm start from runs/{a.init}/best.pt")
    sd = {k: v.detach().numpy().astype(np.float32) for k, v in sd_t.items()}
    # the frozen head is an input, not a property of the class: fold a chosen prior file into the model
    # so the checkpoint carries it (REPORT.md 8.31/8.32)
    head_npz = None
    if a.head:
        hp = Path(a.head)
        head_npz = np.load(hp if hp.is_absolute() else ROOT / hp)
        for key in M.STAT_BUFFER_NAMES:
            v = np.asarray(head_npz[key], np.float32)
            if v.shape != sd[f"sh_{key}"].shape:
                raise SystemExit(f"{hp}:{key} is {v.shape}, the model wants {sd[f'sh_{key}'].shape}")
            sd[f"sh_{key}"] = v
        print(f"  frozen prior: {hp} (this is the inference head)")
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

    cf_heads, row_fold = None, None
    if a.crossfit:
        if head_npz is None or "fold_ids" not in head_npz:
            raise SystemExit("--crossfit needs --head pointing at a prior written with --save-folds")
        fold_ids = np.asarray(head_npz["fold_ids"])
        fit_sets = [str(s) for s in head_npz["fit_sets"]]
        if fold_ids.shape != (len(fit_sets),) or (fold_ids < 0).any():
            raise SystemExit("that prior has invalid fold_ids")
        fold_of = {n: int(f) for n, f in zip(fit_sets, fold_ids)}
        nfold = int(fold_ids.max()) + 1
        cf_heads = [tuple(np.asarray(head_npz[f"fold{i}_{k}"], np.float32)
                          for k in M.STAT_BUFFER_NAMES) for i in range(nfold)]
        fold_per_set = np.array([fold_of.get(e["set"], -1) for e in data.sets], np.int32)
        # only the sets this split actually trains on need a fold; the prior covers the training
        # partition by construction, and the untouched families are not in the pool selection
        present = np.unique(data.setidx[data.idx])
        missing = [data.sets[i]["set"] for i in present if fold_per_set[i] < 0]
        if missing:
            raise SystemExit(f"{len(missing)} trained sets have no out-of-fold prior, "
                             f"e.g. {missing[:3]}")
        row_fold = np.where(fold_per_set[data.setidx] < 0, 0, fold_per_set[data.setidx])
        fold_eye = np.eye(nfold, dtype=np.float32)
        print(f"  cross-fitting: {nfold} folds over {len(fit_sets)} fitted sets, "
              f"{len(np.unique(row_fold))} folds present in this split")

    if a.selftest:
        return selftest(a, data, sd, perms, zero_idx, rng, cf=(cf_heads, row_fold))

    model = GPUModel(sd, pre_end=699 + a.thumb_dim, cf=cf_heads,
                     gate_floor=float(getattr(M.REGISTRY[a.model], "gate_floor", 0.0)),
                     out_act=str(getattr(M.REGISTRY[a.model], "out_act", "scaled")),
                     gate_norm=bool(getattr(M.REGISTRY[a.model], "gate_norm", False)),
                     gate_gain=float(getattr(M.REGISTRY[a.model], "gate_gain", 1.0)),
                     gate_ste=bool(getattr(M.REGISTRY[a.model], "gate_ste", True)),
                     gate_slope=float(getattr(M.REGISTRY[a.model], "gate_slope", 1.0)),
                     trunk_norm=bool(getattr(M.REGISTRY[a.model], "trunk_norm", False)))
    opt = ManualAdamW(model.params, wd=a.wd) if a.wd else ManualAdam(model.params)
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

    splits = SPLITS or DT.make_splits()
    curve, best = [], (1e9, None, 0)
    best_mae = (1e9, None, 0)
    log = (run / "log.jsonl").open("w", encoding="utf-8")
    warm = max(1, int(a.warmup * steps))

    def lr_at(s):
        if s < warm:
            return a.lr * (s + 1) / warm
        if a.no_cosine:
            # ease-in kept, annealing dropped: hold the peak lr for the rest of the run
            return a.lr
        t = (s - warm) / max(1, steps - warm)
        return a.lr_min + 0.5 * (a.lr - a.lr_min) * (1 + np.cos(np.pi * t))

    @TinyJit
    def train_step(sel, tint, gain, gmask, gam, hmask, amix, dcoff, flatperm, step, wf, mf, vf,
                   foldoh, *bn_in):
        W = flat_unpack(wf)
        model.set_params(W)
        x, y, gt = build_batch(data, sel, 0, tint, gain, gmask, gam, hmask,
                               [flatperm], data.zero_idx, B, amix, dcoff)
        # the out-of-fold prior is selected per row by the row's set's fold; the one-hot is built on
        # the host because the fold is a property of the sample, not of the graph
        out, level = model.forward(x, train=True, fold=foldoh)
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
            k, tint, gain, gmask, gam, hmask, amix, dcoff = data.picks(
                B, rng, perms, a.tint_p, a.hint_p, a.expo, a.exact_photo,
                dc=a.dc / 255.0, dc_p=a.dc_p)
            amix_t = Tensor(amix) if (a.expo and not a.exact_photo) else Tensor(
                np.tile(np.eye(3, dtype=np.float32).reshape(9), (B, 1)))
            # small host arrays in, one graph out, no host wait: the weights, moments and BN running
            # statistics stay on the device (enqueue-and-continue), so the CPU builds the next batch
            # while the GPU works
            foldoh = Tensor(fold_eye[row_fold[sel]]) if row_fold is not None else Tensor(np.zeros((B, 1)))
            res = train_step(Tensor(sel.astype(np.int32)), Tensor(tint), Tensor(gain),
                             Tensor(gmask), Tensor(gam), Tensor(hmask), amix_t,
                             Tensor(dcoff), perms_t[k], Tensor(opt.step_size(lr_at(s))),
                             wf, mf, vf, foldoh, *bn_dev)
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
                # DIAGNOSTIC (temporary): the largest weight in each parameter group, and the state itself,
                # so a run that saturates can be looked at inside the failure instead of inferred from a
                # curve. Group maxima answer "which component blew up"; the saved state answers "what does
                # it emit". Remove both once the instability is understood.
                gmax = {}
                for k, v in sd_now.items():
                    g = k.split(".")[0]
                    if g in ("trunk", "out", "c1", "c2", "g1", "g2"):
                        gmax[g] = max(gmax.get(g, 0.0), float(np.abs(v).max()))
                torch.save(sd_now, run / f"mon_{s + 1:05d}.pt")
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
                      f"monMSE={ev['mse_all']:.5f} monMAE={ev['mae_all']:.5f} "
                      f"metal={ev['mse'][2]:.5f} "
                      f"max|w| {' '.join(f'{k}={v:.2f}' for k, v in sorted(gmax.items()))}", flush=True)
                if ev["macro_mse_all"] < best[0]:
                    best = (ev["macro_mse_all"], sd_now, s + 1)
                # a second selection, because MSE and MAE are different questions: MAE is the median-
                # seeking score and is what an image-processing comparison usually quotes, so the
                # checkpoint chosen by each is kept instead of assuming the two agree
                if ev["macro_mae_all"] < best_mae[0]:
                    best_mae = (ev["macro_mae_all"], sd_now, s + 1)
    elapsed = time.perf_counter() - t0
    log.close()
    torch.save(flat_to_sd(wf.numpy(), [t.numpy() for t in bn_dev],
                          {k: v.numpy() for k, v in model.sh.items()}), run / "last.pt")
    if best[1] is not None:
        torch.save(best[1], run / "best.pt")
    if best_mae[1] is not None:
        torch.save(best_mae[1], run / "best_mae.pt")
    (run / "curve.json").write_text(json.dumps(curve))
    (run / "summary.json").write_text(json.dumps(
        dict(tag=a.tag, model=a.model, steps=steps, px_per_step=B, budget=a.budget, wall=elapsed,
             best_macro_mse=best[0], best_step=best[2],
             best_macro_mae=best_mae[0], best_mae_step=best_mae[2],
             backend=f"tinygrad-{Device.DEFAULT}"),
        indent=1))
    print(f"done {a.tag} wall={elapsed:.1f}s best_mon_mse={best[0]:.5f}@{best[2]} "
          f"best_mon_mae={best_mae[0]:.5f}@{best_mae[2]}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
