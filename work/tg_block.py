"""Train BlockUNet on the GPU: tinygrad + TinyJit, host augmentation from the torch sampler.

    work\\.venv\\Scripts\\python.exe work\\tg_block.py --tag block_tg --budget 25e6

The forward/backward/Adam/BatchNorm-running-statistic update is one TinyJit graph.  Weights are
carried through the graph as flat tensors (in place stores do not replay), and checkpoints are
written as ordinary torch state dicts so `runs.load_run`, `final_eval.py` and `qualitative.py`
work unchanged.

Conventions:
  * crop is the input block; the emitted block is crop - 240 (the valid interior).
  * the crop is circularly padded by `--pad` px before it reaches the network, so the zero padding
    of the conv stack at the crop edge cannot reach the supervised window.  The sampler's crops
    already wrap on the texture, so the circular pad is the true continuation.
  * the jit's BN uses batch statistics; the running mean/variance (unbiased, momentum 0.1, as
    torch's BatchNorm2d) are updated through the graph and written to the checkpoint.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "work"))

# the device env has to exist before tinygrad is imported
os.environ.setdefault("DEV", "CL")
os.environ.setdefault("PARALLEL", "0")
os.environ.setdefault("XDG_CACHE_HOME", str(ROOT / ".tgc"))
from tinygrad import Context, Device, Tensor, TinyJit  # noqa: E402

from pbrnet import data as DT  # noqa: E402
from pbrnet import evaluate as EV  # noqa: E402
from pbrnet import models as M  # noqa: E402

RUNS = ROOT / "runs"

# ------------------------------------------------------------------ flat parameter transport
class Flat:
    def __init__(self, keys, shapes):
        self.keys = keys
        self.shapes = shapes
        self.lens = [int(np.prod(s)) for s in shapes]
        self.offs = [0]
        for n in self.lens:
            self.offs.append(self.offs[-1] + n)
        self.n = self.offs[-1]

    def unpack(self, flat):
        return {k: flat[self.offs[i]: self.offs[i + 1]].reshape(*self.shapes[i])
                for i, k in enumerate(self.keys)}

    def pack(self, d):
        return Tensor.cat(*[d[k].flatten() for k in self.keys])

    def numpy(self, flat):
        return flat.numpy()


class ManualAdam:
    def __init__(self, params, b1=0.9, b2=0.999, eps=1e-8):
        self.b1, self.b2, self.eps = b1, b2, eps
        self.m = [np.zeros_like(p) for p in params]
        self.v = [np.zeros_like(p) for p in params]
        self.t = 0

    def flat_moments(self):
        return (Tensor(np.concatenate([m.ravel() for m in self.m])).realize(),
                Tensor(np.concatenate([v.ravel() for v in self.v])).realize())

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
            g = w * 0 if g is None else g
            g = g if not clip else g / scale
            m = m * self.b1 + g * (1 - self.b1)
            v = v * self.b2 + (g * g) * (1 - self.b2)
            W2.append(w - lr_t * m / (v.sqrt() * inv_sqrt_bc2 + self.eps))
            M2.append(m)
            V2.append(v)
        return W2, M2, V2


def make_sd(tm):
    sd = tm.state_dict()
    train_keys = [k for k in sd if not k.endswith(("running_mean", "running_var", "num_batches_tracked"))]
    run_keys = [k for k in sd if k.endswith(("running_mean", "running_var"))]
    train0 = np.concatenate([sd[k].detach().cpu().numpy().ravel() for k in train_keys]).astype(np.float32)
    run0 = np.concatenate([sd[k].detach().cpu().numpy().ravel() for k in run_keys]).astype(np.float32)
    return sd, train_keys, run_keys, train0, run0


def assemble_sd(train_keys, run_keys, w_flat, r_flat, nbt):
    sd = {}
    off = 0
    for k in train_keys:
        shape = SD_SHAPES[k]
        n = int(np.prod(shape))
        sd[k] = torch.from_numpy(np.array(w_flat[off: off + n], dtype=np.float32).reshape(shape))
        off += n
    off = 0
    for k in run_keys:
        shape = SD_SHAPES[k]
        n = int(np.prod(shape))
        sd[k] = torch.from_numpy(np.array(r_flat[off: off + n], dtype=np.float32).reshape(shape))
        off += n
    return sd


SD_SHAPES = {}


def _bands(x, n):
    """Fixed multi-octave input bands: box-pooled copies of the block."""
    planes = [x]
    for k in range(1, n):
        b = x.avg_pool2d((2 ** k, 2 ** k))
        b = b.interpolate((x.shape[-2], x.shape[-1]), mode="linear", align_corners=False)
        planes.append(b)
    return Tensor.cat(*planes, dim=1)


def block_desc(x, start, n, thv=None):
    """The 672-d descriptor (+ the 192 thumbnail values) at the n x n output block."""
    from pbrnet import descriptor as DD
    S = x.shape[-1]
    ys = torch.arange(start, start + n).repeat_interleave(n)
    xs = torch.arange(start, start + n).repeat(n)
    hint = torch.full((len(ys),), 0.5)
    out = []
    for b in range(x.shape[0]):
        pyr = DD.build_pyramid(x[b: b + 1].contiguous(), "circular")
        out.append(DD.sample_exact(pyr, ys, xs, S, S, "circular", hint))
    d = torch.cat(out, 0)
    from pbrnet import descriptor as DD
    d = torch.cat([d, DD.colour_feats(d)], 1)
    if thv is not None:
        d = torch.cat([d, thv.repeat_interleave(n * n, 0)], 1)
    return d.numpy()


def main():
    global SD_SHAPES
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="block_tg")
    ap.add_argument("--crop", type=int, default=320)
    ap.add_argument("--bs", type=int, default=4)
    ap.add_argument("--pad", type=int, default=16)
    ap.add_argument("--budget", type=float, default=25e6)
    ap.add_argument("--lr", type=float, default=3e-3)
    ap.add_argument("--lr_min", type=float, default=1e-4)
    ap.add_argument("--warmup", type=float, default=0.05)
    ap.add_argument("--clip", type=float, default=1.0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--n_monitors", type=int, default=10)
    ap.add_argument("--raw_head", action="store_true",
                    help="feed the raw padded input to the 1x1 head (keeps per-image colour)")
    ap.add_argument("--valid", action="store_true",
                    help="train BlockUNetValid: valid convs, cropped skips, depthwise-separable")
    ap.add_argument("--stats", action="store_true",
                    help="per-pixel multi-scale colour statistics head")
    ap.add_argument("--desc", action="store_true",
                    help="672-d multi-octave descriptor MLP beside the conv path")
    ap.add_argument("--ch", default="48,64,80,96,112,112",
                    help="encoder/decoder channel tuple")
    ap.add_argument("--no_gate", action="store_true",
                    help="DescrBlock without the thumbnail metalness gate")
    ap.add_argument("--no_local", action="store_true",
                    help="DescrBlock without the 9x9 local operator")
    ap.add_argument("--descblock", action="store_true",
                    help="train DescrBlock: descriptor features + shallow conv on the 16x16 grid")
    ap.add_argument("--desc_mid", action="store_true",
                    help="inject the descriptor at the bottleneck instead of the output MLP")
    ap.add_argument("--desc_ctx", type=int, default=0,
                    help="descriptor context window in pixels (0 = the block itself)")
    ap.add_argument("--bands", type=int, default=1,
                    help="multi-octave input bands for BlockUNetValid (1 = raw RGB only)")
    ap.add_argument("--limit_sets", type=int, default=0)
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--profile_steps", type=int, default=0,
                    help="time the parts of N training steps and exit")
    ap.add_argument("--overfit", type=int, default=0,
                    help="train this many steps on one fixed batch and print the loss")
    a = ap.parse_args()
    assert a.crop > 240, "crop must exceed the 240-px receptive-field margin"
    valid = a.crop - 240
    assert a.crop % 32 == 0, "crop must be a multiple of 32"
    S = a.crop + 2 * a.pad

    np.random.seed(a.seed)
    torch.manual_seed(a.seed)
    splits = DT.make_splits()
    sets = splits["train"][: a.limit_sets] if a.limit_sets else splits["train"]

    # torch model: parameter shapes, initialisation and evaluation
    model_name = "descrblock" if a.descblock else ("blockunet_valid" if a.valid else "blockunet")
    SKIPCROP = {4: 0, 3: 4, 2: 12, 1: 26, 0: 56}
    ch = tuple(int(x) for x in a.ch.split(","))
    tm = M.build("descrblock", local=not a.no_local, gate=not a.no_gate) if a.descblock else (M.build(model_name, ch=ch, bands=a.bands, stats=a.stats, desc=a.desc, desc_ctx=a.desc_ctx, desc_mid=a.desc_mid) if a.valid else M.build(model_name, raw_head=a.raw_head))
    tm.train()
    sd, train_keys, run_keys, train0, run0 = make_sd(tm)
    SD_SHAPES = {k: tuple(v.shape) for k, v in sd.items()}
    flat = Flat(train_keys, [SD_SHAPES[k] for k in train_keys])
    rflat = Flat(run_keys, [SD_SHAPES[k] for k in run_keys])
    n_params = flat.n
    adam = ManualAdam([np.zeros(n, np.float32) for n in flat.lens])
    m0, v0 = adam.flat_moments()

    def net(x, P):
        stats = {}

        def bn(y, key):
            mu = y.mean(axis=(0, 2, 3), keepdim=True)
            vb = y.var(axis=(0, 2, 3), keepdim=True, correction=0)
            vu = y.var(axis=(0, 2, 3), keepdim=True, correction=1)
            stats[key + ".running_mean"] = mu.reshape(-1)
            stats[key + ".running_var"] = vu.reshape(-1)
            return (y - mu) / (vb + 1e-5).sqrt() * P[key + ".weight"].reshape(1, -1, 1, 1) \
                + P[key + ".bias"].reshape(1, -1, 1, 1)

        def cv(x, name, stride=1, pad=1):
            return bn(x.conv2d(P[name + ".conv.weight"], stride=stride, padding=pad),
                      name + ".bn").relu()

        h0 = cv(x, "stem")
        h1 = cv(cv(h0, "down1", stride=2), "e1")
        h2 = cv(cv(h1, "down2", stride=2), "e2")
        h3 = cv(cv(h2, "down3", stride=2), "e3")
        h4 = cv(cv(h3, "down4", stride=2), "e4")
        u = cv(h4, "down5", stride=2)
        u = u.interpolate((S // 16, S // 16), mode="linear", align_corners=False)
        u = cv(cv(u.cat(h4, dim=1), "f4", pad=0), "d4")
        u = u.interpolate((S // 8, S // 8), mode="linear", align_corners=False)
        u = cv(cv(u.cat(h3, dim=1), "f3", pad=0), "d3")
        u = u.interpolate((S // 4, S // 4), mode="linear", align_corners=False)
        u = cv(u.cat(h2, dim=1), "f2", pad=0)
        u = u.interpolate((S // 2, S // 2), mode="linear", align_corners=False)
        u = cv(cv(u.cat(h1, dim=1), "f1", pad=0), "d1")
        u = u.conv_transpose2d(P["up0.weight"], stride=2, padding=1)
        u = bn(u, "bn0").relu()
        u = cv(cv(u.cat(h0, dim=1), "f0", pad=0), "d0")
        if a.raw_head:
            u = u.cat(x, dim=1)
        y = u.conv2d(P["head.weight"], padding=0) + P["head.bias"].reshape(1, -1, 1, 1)
        # valid interior is [136, S-104); the requested block is the centre `valid` rows/cols
        off = (S - 240 - valid) // 2
        return y[:, :, 136 + off: 136 + off + valid, 136 + off: 136 + off + valid], stats

    def net_valid(x, P, descf):
        stats = {}
        nb = x.shape[0]

        def bn(y, key):
            mu = y.mean(axis=(0, 2, 3), keepdim=True)
            vb = y.var(axis=(0, 2, 3), keepdim=True, correction=0)
            vu = y.var(axis=(0, 2, 3), keepdim=True, correction=1)
            stats[key + ".running_mean"] = mu.reshape(-1)
            stats[key + ".running_var"] = vu.reshape(-1)
            return (y - mu) / (vb + 1e-5).sqrt() * P[key + ".weight"].reshape(1, -1, 1, 1) \
                + P[key + ".bias"].reshape(1, -1, 1, 1)

        def cv(x, name, stride=1):
            y = x.conv2d(P[name + ".conv.weight"], stride=stride, padding=0)
            return bn(y, name + ".bn").relu()

        def dst(x, name, stride=1):
            dw = P[name + ".dw.weight"]
            y = x.conv2d(dw, stride=stride, padding=0, groups=dw.shape[0])
            y = bn(y, name + ".bn1").relu()
            y = bn(y.conv2d(P[name + ".pw.weight"], padding=0), name + ".bn2").relu()
            return y

        h0 = cv(_bands(x, a.bands) if a.bands > 1 else x, "stem")
        h1 = dst(dst(h0, "down1", 2), "e1")
        h2 = dst(dst(h1, "down2", 2), "e2")
        h3 = dst(dst(h2, "down3", 2), "e3")
        h4 = dst(dst(h3, "down4", 2), "e4")
        if a.desc_mid:
            dm = descf.reshape(nb, valid, valid, 891).permute(0, 3, 1, 2)
            dm = dm.conv2d(P["dproj.weight"], padding=0) + P["dproj.bias"].reshape(1, -1, 1, 1)
            dm = dm.interpolate((h4.shape[-2], h4.shape[-1]), mode="linear", align_corners=False)
            h4 = h4 + dm.conv2d(P["dadd.weight"], padding=0) + P["dadd.bias"].reshape(1, -1, 1, 1)
        u = dst(h4, "down5", 2)
        for lvl, skip in ((4, h4), (3, h3), (2, h2), (1, h1), (0, h0)):
            n = 2 * u.shape[-1]
            u = u.interpolate((n, n), mode="linear", align_corners=False)
            d = SKIPCROP[lvl]
            u = u.cat(skip[:, :, d: d + u.shape[-2], d: d + u.shape[-1]], dim=1)
            u = cv(u, f"f{lvl}")
            if lvl != 2:
                u = dst(u, f"d{lvl}")
        y = u.conv2d(P["head.weight"], padding=0) + P["head.bias"].reshape(1, -1, 1, 1)
        off = (S - 240 - valid) // 2
        b0 = 62 + off
        y = y[:, :, b0: b0 + valid, b0: b0 + valid]
        if a.stats:
            planes = [x]
            for k in (2, 4, 8, 16, 32):
                p = x.avg_pool2d((k, k))
                p = p.interpolate((x.shape[-2], x.shape[-1]), mode="linear", align_corners=False)
                planes.append(p)
            f = Tensor.cat(*planes, dim=1)[:, :, b0: b0 + valid, b0: b0 + valid]
            f = f.permute(0, 2, 3, 1).reshape(nb * valid * valid, 18)
            q = (f @ P["sw1.weight"].T + P["sw1.bias"]).relu()
            q = q @ P["sw2.weight"].T + P["sw2.bias"]
            y = y + q.reshape(nb, valid, valid, 3).permute(0, 3, 1, 2)
        if a.desc and not a.desc_mid:
            q = (descf @ P["dw1.weight"].T + P["dw1.bias"]).relu()
            q = (q @ P["dw2.weight"].T + P["dw2.bias"]).relu()
            q = q @ P["dw3.weight"].T + P["dw3.bias"]
            y = y + q.reshape(nb, valid, valid, 3).permute(0, 3, 1, 2)
        return y, stats

    def net_descblock(x, P, descf):
        stats = {}

        def bn(y, key):
            mu = y.mean(axis=(0, 2, 3), keepdim=True)
            vb = y.var(axis=(0, 2, 3), keepdim=True, correction=0)
            vu = y.var(axis=(0, 2, 3), keepdim=True, correction=1)
            stats[key + ".running_mean"] = mu.reshape(-1)
            stats[key + ".running_var"] = vu.reshape(-1)
            return (y - mu) / (vb + 1e-5).sqrt() * P[key + ".weight"].reshape(1, -1, 1, 1) \
                + P[key + ".bias"].reshape(1, -1, 1, 1)

        nb = x.shape[0]
        bh, bw = x.shape[-2] - 240, x.shape[-1] - 240
        d0 = descf
        if not a.no_local:
            npix = descf.shape[0]
            g = descf[:, 3:246].reshape(npix, 81, 3).permute(0, 2, 1).reshape(npix, 3, 9, 9)
            h1 = bn(g.conv2d(P["l1.weight"]), "lb1").relu()
            c1v = h1[:, :, 3, 3]
            h2 = bn(h1.conv2d(P["l2.weight"]), "lb2").relu()
            c2v = h2[:, :, 2, 2]
            tex = (h1 - c1v.reshape(npix, -1, 1, 1)).abs().mean(axis=(2, 3))
            gavg = h1.mean(axis=(2, 3))
            descf = Tensor.cat(descf, c1v, c2v, tex, gavg, dim=1)
        z = (descf @ P["t1.weight"].T + P["t1.bias"]).relu()
        z = (z @ P["t2.weight"].T + P["t2.bias"]).relu()
        z = z.reshape(nb, bh, bw, 64).permute(0, 3, 1, 2)
        z = bn(z.conv2d(P["c1.weight"], padding=1) + P["c1.bias"].reshape(1, -1, 1, 1), "b1").relu()
        z = bn(z.conv2d(P["c2.weight"], padding=1) + P["c2.bias"].reshape(1, -1, 1, 1), "b2").relu()
        y = z.conv2d(P["head.weight"], padding=0) + P["head.bias"].reshape(1, -1, 1, 1)
        if not a.no_gate:
            g = (d0[:, 699:] @ P["g1.weight"].T + P["g1.bias"]).relu()
            g = (g @ P["g2.weight"].T + P["g2.bias"] - 0.5).sigmoid()
            y = Tensor.cat(y[:, :2], y[:, 2:3] * g.reshape(nb, 1, bh, bw), dim=1)
        return y, stats

    def net_any(x, P, descf):
        if a.descblock:
            return net_descblock(x, P, descf)
        return net_valid(x, P, descf) if a.valid else net(x, P)

    r0 = Tensor(run0).realize()

    def train_step(x, y, descf, step, wf, mf, vf, rf):
        P = flat.unpack(wf)
        R = rflat.unpack(rf)
        out, stats = net_any(x, P, descf)
        loss = (out - y).square().mean()
        W = [P[k] for k in train_keys]
        for w in W:
            w.grad = None
        loss.backward()
        M = [flat.unpack(mf)[k] for k in train_keys]
        V = [flat.unpack(vf)[k] for k in train_keys]
        W2, M2, V2 = adam.update(W, M, V, step, clip=a.clip)
        mom = 0.1
        R2 = [(1 - mom) * R[k] + mom * stats[k] for k in run_keys]
        return loss, flat.pack(dict(zip(train_keys, W2))), flat.pack(dict(zip(train_keys, M2))), \
            flat.pack(dict(zip(train_keys, V2))), rflat.pack(dict(zip(run_keys, R2)))

    jit = TinyJit(train_step)

    if a.selftest:
        # same weights, same input, both using batch statistics and zero conv padding
        rng = np.random.default_rng(0)
        xnp = rng.random((2, 3, S, S), dtype=np.float32)
        off = (S - 240 - valid) // 2
        tv = F.adaptive_avg_pool2d(torch.from_numpy(xnp), 8).reshape(xnp.shape[0], -1)
        dnp = block_desc(torch.from_numpy(xnp), 120 + off, valid, tv)
        P = flat.unpack(Tensor(train0).realize())
        out_tg, _ = net_any(Tensor(xnp), P, Tensor(dnp))
        tm.load_state_dict(sd)
        tm.pad_mode = "constant"
        tm.train()
        tm._desc = torch.from_numpy(dnp)
        with torch.no_grad():
            out_torch = tm(torch.from_numpy(xnp))
        a_np, b_np = out_tg.numpy(), out_torch.numpy()
        b_np = b_np[:, :, off: off + valid, off: off + valid]
        print(f"selftest: tinygrad vs torch  max|diff| {np.abs(a_np - b_np).max():.3e}  "
              f"mean|diff| {np.abs(a_np - b_np).mean():.3e}")
        return

    scrop = a.desc_ctx if (a.desc and a.desc_ctx) else a.crop
    sampler = DT.TrainSampler(sets, crop=scrop, seed=a.seed)
    if a.overfit:
        x, y, th = sampler.sample(a.bs)
        x = F.pad(x, (a.pad, a.pad, a.pad, a.pad), mode="circular")
        y = y[:, :, 120: 120 + valid, 120: 120 + valid]
        tv = F.adaptive_avg_pool2d(th, 8).reshape(th.shape[0], -1)
        xj = Tensor(x.numpy())
        yj = Tensor(y.numpy())
        off_o = (S - 240 - valid) // 2
        descf = Tensor(block_desc(x, 120 + off_o, valid, tv))
        wf = Tensor(train0).realize()
        mf, vf = m0, v0
        rf = r0
        with Context(TRAINING=1):
            for s in range(a.overfit):
                bc1, bc2 = 1 - 0.9 ** (s + 1), 1 - 0.999 ** (s + 1)
                lr_t = Tensor(np.array([a.lr / bc1, 1.0 / np.sqrt(bc2)], np.float32))
                res = jit(xj, yj, descf, lr_t, wf, mf, vf, rf)
                loss, wf, mf, vf, rf = res
                Tensor.realize(*res)
                if s % 5 == 0 or s == a.overfit - 1:
                    print(f"  overfit step {s:3d} loss {float(loss.numpy()):.5f}", flush=True)
        return
    px_per_step = a.bs * valid * valid
    steps = int(a.budget / px_per_step)
    mon_every = max(1, steps // a.n_monitors) if a.n_monitors else 0
    warm = max(1, int(a.warmup * steps))

    def lr_at(s):
        if s < warm:
            return a.lr * (s + 1) / warm
        t = (s - warm) / max(1, steps - warm)
        return a.lr_min + 0.5 * (a.lr - a.lr_min) * (1 + math.cos(math.pi * t))

    run = RUNS / a.tag
    run.mkdir(parents=True, exist_ok=True)
    cfg = dict(tag=a.tag, model=model_name, backend=f"tinygrad-{Device.DEFAULT}", crop=a.crop, bands=a.bands, stats=a.stats, desc=a.desc, desc_ctx=a.desc_ctx, desc_mid=a.desc_mid, ch=list(ch), local=(not a.no_local), gate=(not a.no_gate),
               bs=a.bs, pad=a.pad, budget=a.budget, lr=a.lr, lr_min=a.lr_min, warmup=a.warmup,
               clip=a.clip, loss="mse", seed=a.seed, n_params=n_params, steps=steps,
               px_per_step=px_per_step, data=str(DT.DATA), raw_head=a.raw_head)
    (run / "config.json").write_text(json.dumps(cfg, indent=1))
    log = (run / "log.jsonl").open("w", encoding="utf-8")
    print(f"{a.tag}: BlockUNet on tinygrad/{Device.DEFAULT}, {n_params:,} params, "
          f"{steps} steps x {px_per_step} sup px ({a.crop} in -> {valid} out), "
          f"mon every {mon_every}, lr {a.lr} -> {a.lr_min}", flush=True)

    wf = Tensor(train0).realize()
    mf, vf = m0, v0
    rf = r0
    if a.profile_steps:
        tt = dict(sample=0.0, desc=0.0, host=0.0, jit=0.0, realize=0.0)
        off_o = (S - 240 - valid) // 2
        with Context(TRAINING=1):
            for s in range(a.profile_steps + 2):
                q0 = time.perf_counter()
                x, y, th = sampler.sample(a.bs)
                x = F.pad(x, (a.pad, a.pad, a.pad, a.pad), mode="circular")
                y = y[:, :, 120: 120 + valid, 120: 120 + valid]
                tv = F.adaptive_avg_pool2d(th, 8).reshape(th.shape[0], -1)
                q1 = time.perf_counter()
                dfj = Tensor(block_desc(x, 120 + off_o, valid, tv)) if a.desc else Tensor(
                    np.zeros((1, 1), np.float32))
                xj = Tensor(x.numpy())
                yj = Tensor(y.numpy())
                lr_t = Tensor(adam.step_size(lr_at(s)))
                q2 = time.perf_counter()
                res = jit(xj, yj, dfj, lr_t, wf, mf, vf, rf)
                q4 = time.perf_counter()
                loss, wf, mf, vf, rf = res
                Tensor.realize(*res)
                q5 = time.perf_counter()
                if s >= 2:
                    tt["sample"] += q1 - q0
                    tt["desc"] += q2 - q1
                    tt["host"] += q2 - q2
                    tt["jit"] += q4 - q2
                    tt["realize"] += q5 - q4
        print("per step ms:", {k: round(v / a.profile_steps * 1000, 1) for k, v in tt.items()})
        return
    best = (1e9, None, 0)
    curve = []
    tm_eval = M.build("descrblock", local=not a.no_local, gate=not a.no_gate) if a.descblock else (M.build(model_name, ch=ch, bands=a.bands, stats=a.stats, desc=a.desc,
                      desc_ctx=a.desc_ctx, desc_mid=a.desc_mid) if a.valid else M.build(model_name, raw_head=a.raw_head))
    t0 = time.perf_counter()
    with Context(TRAINING=1):
        for s in range(steps):
            ts = time.perf_counter()
            x, y, th = sampler.sample(a.bs)
            tv = F.adaptive_avg_pool2d(th, 8).reshape(th.shape[0], -1)
            if a.desc and a.desc_ctx:
                c0 = (a.desc_ctx - a.crop) // 2
                t0c = c0 + 120
                xin = x[..., c0: c0 + a.crop, c0: c0 + a.crop]
                yt = y[..., t0c: t0c + valid, t0c: t0c + valid]
                dnp = block_desc(x, t0c, valid, tv)
            else:
                xin = F.pad(x, (a.pad, a.pad, a.pad, a.pad), mode="circular")
                yt = y[:, :, 120: 120 + valid, 120: 120 + valid]
                off_o = (S - 240 - valid) // 2
                dnp = block_desc(x, 120 + off_o, valid, tv) if (a.desc or a.descblock) else None
            xj = Tensor(xin.numpy())
            yj = Tensor(yt.numpy())
            dfj = Tensor(dnp) if dnp is not None else Tensor(np.zeros((1, 1), np.float32))
            res = jit(xj, yj, dfj, Tensor(adam.step_size(lr_at(s))), wf, mf, vf, rf)
            loss, wf, mf, vf, rf = res
            Tensor.realize(*res)
            if mon_every and ((s + 1) % mon_every == 0 or s == steps - 1):
                w_np = wf.numpy()
                r_np = rf.numpy()
                tm_eval.load_state_dict(assemble_sd(train_keys, run_keys, w_np, r_np, s + 1), strict=False)
                tm_eval.eval()
                ev = EV.evaluate(tm_eval, "mon", splits)
                el = time.perf_counter() - t0
                rec = dict(step=s + 1, px=(s + 1) * px_per_step, t=el, loss=float(loss.numpy()),
                           **ev)
                curve.append(rec)
                log.write(json.dumps(rec) + "\n")
                log.flush()
                print(f"  step {s+1:6d} px={(s+1)*px_per_step/1e6:6.2f}M t={el:6.1f}s "
                      f"loss={rec['loss']:.4f} monMAE={ev['mae_all']:.4f} monMSE={ev['mse_all']:.5f} "
                      f"macMSE={ev['macro_mse_all']:.5f} stepms={(time.perf_counter()-ts)*1000:.1f}",
                      flush=True)
                if ev["macro_mse_all"] < best[0]:
                    best = (ev["macro_mse_all"], {k: v.clone() for k, v in
                                                   assemble_sd(train_keys, run_keys, w_np, r_np, s + 1).items()},
                            s + 1)
    wall = time.perf_counter() - t0
    sd_last = assemble_sd(train_keys, run_keys, wf.numpy(), rf.numpy(), steps)
    torch.save(sd_last, run / "last.pt")
    if best[1] is not None:
        torch.save(best[1], run / "best.pt")
    (run / "curve.json").write_text(json.dumps(curve))
    summary = dict(tag=a.tag, model="blockunet", n_params=n_params, steps=steps,
                   px_per_step=px_per_step, budget=a.budget, wall=wall,
                   best_macro_mse=best[0], best_step=best[2], backend=cfg["backend"])
    (run / "summary.json").write_text(json.dumps(summary, indent=1))
    print(f"done {a.tag} wall={wall:.1f}s best_mon_mse={best[0]:.5f}@{best[2]}")
    log.close()


if __name__ == "__main__":
    main()




















