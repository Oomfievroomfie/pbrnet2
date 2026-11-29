"""Shared trainer for every candidate (including the retrained baseline)."""
from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from pbrnet import data as DT
from pbrnet import descriptor as D
from pbrnet import evaluate as EV
from pbrnet import models as M

ROOT = Path(__file__).resolve().parent.parent
RUNS = ROOT / "runs"
POOL = ROOT / "data" / "baseline_pool"


def smooth_l1(pred, tgt, beta):
    d = (pred - tgt).abs()
    return torch.where(d < beta, 0.5 * d * d / beta, d - 0.5 * beta).mean()


def make_loss(name, beta, w=(1.0, 1.0, 1.0)):
    wt = torch.tensor(w, dtype=torch.float32)
    wt = wt * (3.0 / wt.sum())

    def f(p, t):
        e = p - t
        d = e.abs()
        if name == "huber":
            l = torch.where(d < beta, 0.5 * d * d / beta, d - 0.5 * beta)
        elif name == "l1":
            l = d
        elif name == "mse":
            l = e * e
        else:
            raise ValueError(name)
        ww = wt.view(1, 3, 1, 1) if l.dim() == 4 else wt.view(1, 3)
        return (l * ww).mean()

    return f


# --------------------------------------------------------------------------- baseline batching
def gauss_kernel(sigma=1.3, r=2):
    x = torch.arange(-r, r + 1).float()
    k = torch.exp(-(x**2) / (2 * sigma**2))
    k = k / k.sum()
    return k


BLUR = gauss_kernel()


class PoolBatcher:
    """Draws augmented (descriptor, target) batches from the precomputed baseline pool."""

    def __init__(self, train_sets, bs, seed=0, cfg=None, stats=False):
        cfg = cfg or {}
        self.stats = stats
        meta = json.loads((POOL / "meta.json").read_text())
        names = {s["set"] for s in train_sets}
        self.idx = np.concatenate(
            [np.arange(m["start"], m["start"] + m["count"]) for m in meta if m["set"] in names]
        ).astype(np.int64)
        self.desc = np.load(POOL / "desc.npy")
        self.tgt = np.load(POOL / "tgt.npy")
        self.setidx = np.load(POOL / "set.npy")
        self.gstats = np.load(ROOT / "data" / "gstats.npy")
        self.bs = bs
        self.rng = np.random.default_rng(seed)
        self.perms = [p.astype(np.int64) for _, p in D.permutations()]
        self.blur_p = cfg.get("blur_p", 0.5)
        self.tint_p = cfg.get("tint_p", 0.5)
        self.hint_p = cfg.get("hint_p", 0.5)
        self.dihedral = cfg.get("dihedral", True)

    def sample(self):
        n = self.bs
        sel = self.idx[self.rng.integers(0, len(self.idx), n)]
        d = np.asarray(self.desc[np.sort(sel)], dtype=np.float32)
        t = np.asarray(self.tgt[np.sort(sel)], dtype=np.float32)
        if len(self.perms) > 1 and self.dihedral:
            P = self.perms[self.rng.integers(0, len(self.perms))]
            rgb = np.ascontiguousarray(d[:, 3:].reshape(n, 223, 3)[:, P])
        else:
            rgb = d[:, 3:].reshape(n, 223, 3).copy()
        hint = d[:, :3].copy()
        # tint
        m = self.rng.random(n) < self.tint_p
        if m.any():
            tint = self.rng.uniform(0.8, 1.2, size=(int(m.sum()), 1, 3)).astype(np.float32)
            rgb[m] *= tint
        # blurred fine 9x9 patch
        m = self.rng.random(n) < self.blur_p
        if m.any():
            k = BLUR
            sub = torch.from_numpy(rgb[m, :81].reshape(-1, 9, 9, 3)).permute(0, 3, 1, 2)
            sub = F.conv2d(F.pad(sub, (2, 2, 0, 0), mode="replicate"), k[None, None, None, :].expand(3, 1, 1, 5), groups=3)
            sub = F.conv2d(F.pad(sub, (0, 0, 2, 2), mode="replicate"), k[None, None, :, None].expand(3, 1, 5, 1), groups=3)
            rgb[m, :81] = sub.permute(0, 2, 3, 1).reshape(-1, 81, 3).numpy()
        # hint dropout
        hint[self.rng.random(n) < self.hint_p] = 0.5
        d = torch.from_numpy(np.concatenate([hint, rgb.reshape(n, -1)], 1))
        if self.stats:
            d = torch.cat([d, torch.from_numpy(self.gstats[self.setidx[sel]])], 1)
        return d, torch.from_numpy(t)


# --------------------------------------------------------------------------- training
def train(args):
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    torch.set_num_threads(args.threads)
    splits = DT.make_splits()
    train_sets = splits["train"]
    if args.limit_sets:
        train_sets = train_sets[: args.limit_sets]

    kw = {}
    if args.gdim is not None and args.model != "baseline":
        kw["gdim"] = args.gdim
    model = M.build(args.model, **kw)
    model.train()

    if getattr(model, "descriptor_model", False):
        batcher = PoolBatcher(
            train_sets,
            args.bs_pixels,
            args.seed,
            cfg=dict(blur_p=0.5, tint_p=0.5, hint_p=0.5 if model.use_hint else 1.0, dihedral=True),
            stats=getattr(model, "needs_stats", False),
        )
        px_per_step = args.bs_pixels
        steps = int(args.budget / px_per_step)
        mon_every = max(1, steps // args.n_monitors)
    else:
        sampler = DT.TrainSampler(train_sets, crop=args.crop, seed=args.seed)
        px_per_step = args.bs * args.crop * args.crop
        steps = int(args.budget / px_per_step)
        mon_every = max(1, steps // args.n_monitors)

    lossf = make_loss(args.loss, args.beta, tuple(args.w))
    opt = torch.optim.Adam(model.parameters(), lr=args.lr, weight_decay=args.wd)
    warm = max(1, int(args.warmup * steps))

    def lr_at(s):
        if s < warm:
            return args.lr * (s + 1) / warm
        p = (s - warm) / max(1, steps - warm)
        return args.lr_min + 0.5 * (args.lr - args.lr_min) * (1 + math.cos(math.pi * p))

    run = RUNS / args.tag
    run.mkdir(parents=True, exist_ok=True)
    log = open(run / "log.jsonl", "w")
    cfg = vars(args).copy()
    cfg.update(n_params=model.n_params, steps=steps, px_per_step=px_per_step, budget=args.budget)
    (run / "config.json").write_text(json.dumps(cfg, indent=1))
    print(f"{args.tag}: params={model.n_params:,} steps={steps} px/step={px_per_step}")

    t0 = time.perf_counter()
    best = (1e9, None, 0)
    curve = []
    for s in range(steps):
        for g in opt.param_groups:
            g["lr"] = lr_at(s)
        if getattr(model, "descriptor_model", False):
            x, y = batcher.sample()
        else:
            x, y, th = sampler.sample(args.bs)
            model.pad_mode = "circular"
            model._global = None
        opt.zero_grad(set_to_none=True)
        out = model(x) if getattr(model, "descriptor_model", False) else model(x, th)
        l = lossf(out, y)
        l.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), args.clip)
        opt.step()

        if (s + 1) % mon_every == 0 or s == steps - 1:
            el = time.perf_counter() - t0
            res = EV.evaluate(model, "mon", splits)
            model.train()
            rec = dict(step=s + 1, px=(s + 1) * px_per_step, t=el, loss=float(l.detach()), **res)
            curve.append(rec)
            log.write(json.dumps(rec) + "\n")
            log.flush()
            print(
                f"  step {s+1:6d} px={(s+1)*px_per_step/1e6:6.2f}M t={el:6.1f}s "
                f"loss={float(l.detach()):.4f} monMAE={res['mae_all']:.4f} monMSE={res['mse_all']:.5f} macMAE={res['macro_mae_all']:.4f} macMSE={res['macro_mse_all']:.5f}",
                flush=True,
            )
            if res["macro_mse_all"] < best[0]:
                best = (res["macro_mse_all"], {k: v.clone() for k, v in model.state_dict().items()}, s + 1)

    elapsed = time.perf_counter() - t0
    torch.save(model.state_dict(), run / "last.pt")
    if best[1] is not None:
        torch.save(best[1], run / "best.pt")
    (run / "curve.json").write_text(json.dumps(curve))
    summary = dict(tag=args.tag, model=args.model, n_params=model.n_params, steps=steps,
                   px_per_step=px_per_step, budget=args.budget, wall=elapsed,
                   best_macro_mse=best[0], best_step=best[2])
    (run / "summary.json").write_text(json.dumps(summary, indent=1))
    print(f"done {args.tag} wall={elapsed:.1f}s best_mon_mse={best[0]:.5f}@{best[2]}")
    log.close()


def get_parser():
    p = argparse.ArgumentParser()
    p.add_argument("--model", default="msunet")
    p.add_argument("--tag", default=None)
    p.add_argument("--budget", type=float, default=25e6)
    p.add_argument("--crop", type=int, default=64)
    p.add_argument("--bs", type=int, default=4)
    p.add_argument("--bs_pixels", type=int, default=1024)
    p.add_argument("--lr", type=float, default=3e-3)
    p.add_argument("--lr_min", type=float, default=1e-4)
    p.add_argument("--wd", type=float, default=0.0)
    p.add_argument("--warmup", type=float, default=0.05)
    p.add_argument("--clip", type=float, default=1.0)
    p.add_argument("--loss", default="huber")
    p.add_argument("--beta", type=float, default=0.1)
    p.add_argument("--w", type=float, nargs=3, default=[1.0, 1.0, 1.0])
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--threads", type=int, default=6)
    p.add_argument("--n_monitors", type=int, default=25)
    p.add_argument("--limit_sets", type=int, default=0)
    p.add_argument("--baseline_ckpt", default=None)
    p.add_argument("--note", default="")
    p.add_argument("--gdim", type=int, default=None)
    return p


if __name__ == "__main__":
    a = get_parser().parse_args()
    if a.tag is None:
        a.tag = a.model
    train(a)






