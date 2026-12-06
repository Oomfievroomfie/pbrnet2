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


def load_set_weights():
    """Per-set sampling weights from work/build_weights.py (1.0 = uniform)."""
    f = ROOT / "data" / "set_weight.json"
    if not f.exists():
        return {}
    return json.loads(f.read_text())


def set_weight_vector(sets, tab):
    return np.array([tab.get(e["set"], 1.0) for e in sets], dtype=np.float64)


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
        elif name == "bce":
            # Same optimum as MSE (the conditional mean of a [0,1] target) but the gradient does
            # not vanish when the sigmoid saturates, which is what under-confidence on the 4 % of
            # metal pixels looks like.  Evaluated on the probability, so no re-parameterisation.
            q = p.clamp(1e-6, 1 - 1e-6)
            l = -(t * torch.log(q) + (1 - t) * torch.log(1 - q))
        elif name == "mse_bce":
            q = p.clamp(1e-6, 1 - 1e-6)
            l = 0.5 * e * e + 0.5 * (-(t * torch.log(q) + (1 - t) * torch.log(1 - q)))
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


def colour_matrix(hue, hused, sat, sused):
    """Per-sample 3x3 hue-and-saturation map, saturation @ hue, flattened to (n, 9).

    Mirror of `work/tg_train.py:colour_matrix` - identical arithmetic, kept in both trainers because the
    device one must not import torch and this one must not import tinygrad. Tint and gain are NOT folded in
    here: they are applied separately as scalar multiplies, as they were before. Folding them in as well
    applied each of them twice, which `work/check_thumb_aug.py` caught as rows that moved when no op had
    been drawn. Hue rotates about the grey axis and preserves luma; saturation mixes toward luma grey.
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


class PoolBatcher:
    """Draws augmented (descriptor, target) batches from the precomputed baseline pool."""

    def __init__(self, train_sets, bs, seed=0, cfg=None, stats=False, colour=False, stathead=None,
                 texture=False):
        cfg = cfg or {}
        self.stats = stats
        self.colour = colour
        self.cumw = None
        self.expo = cfg.get("expo", False)
        # Exact photometric jitter: only ops that the 54-number fingerprint can be moved by *exactly*.
        # A tint or gain above 1 saturates the sample at 1, and saturation is not linear, so the
        # fingerprint (a box-pyramid mean/std) can no longer be derived from the unaugmented one; a
        # gamma cannot be derived at all. Every such sample carried a pairing - augmented pixels,
        # unaugmented fingerprint - that cannot occur at inference, and that fingerprint is the whole
        # input of `head9` and the gate (work/memo_diag.py measures the mismatch: up to 1.06 z against
        # 0.17 z separating two different materials). With tint and gain capped at 1 nothing saturates
        # and the transform is exactly reproducible, which is what makes the pairing consistent.
        self.exact_photo = bool(cfg.get("exact_photo", False))
        self.stathead = stathead
        self.texture = texture
        self.training_dropout = cfg.get("stat_dropout", 0.0)
        self.last_stat_pred = None
        self.last_stat_tgt = None
        if stathead is not None:
            o = np.load(ROOT / "data" / "out_stats.npy").astype(np.float32)
            self.out_stats = torch.from_numpy(o)
            self.stat_prior = torch.from_numpy(o.mean(0, keepdims=True).astype(np.float32))
        meta = json.loads((POOL / "meta.json").read_text())
        names = {s["set"] for s in train_sets}
        self.idx = np.concatenate(
            [np.arange(m["start"], m["start"] + m["count"]) for m in meta if m["set"] in names]
        ).astype(np.int64)
        self.desc = np.load(POOL / "desc.npy")
        self.tgt = np.load(POOL / "tgt.npy")
        self.setidx = np.load(POOL / "set.npy")
        self.gstats = np.load(ROOT / "data" / "gstats.npy")
        # The pool is built at 1x, 0.5x and 0.25x (build_pool.py COUNT), so a sample's scale is
        # recoverable from its offset within its own set. With --stats_scale the fingerprint is taken
        # from the same scale as the descriptor, which is the only pairing that can occur at inference.
        self.count_by_scale = (1000, 500, 250)
        # fingerprint layout from build_stats.py: per level [mean r,g,b, std r,g,b], so channel = j % 3
        self.stats_channel = np.arange(54) % 3
        self.stats_aug = bool(cfg.get("stats_aug"))
        self.baked_scales = None
        self.pool_baked = None
        self.debug_stats = bool(cfg.get("debug_stats"))
        self.last_stats = None
        self.warned_gamma = False
        self.stats_scales = None
        # row_scale is needed by both flags (the audit hook reads it even when only stats_aug is on)
        self.row_scale = np.zeros(len(self.setidx), dtype=np.int64)
        if cfg.get("stats_scale") or self.stats_aug:
            expect = sum(self.count_by_scale)
            counts = {m["count"] for m in meta}
            if counts != {expect}:
                raise SystemExit(f"pool layout changed (counts {counts}); fix count_by_scale")
            # position of each row inside its set gives its scale block
            for m in meta:
                s0 = m["start"]
                k = 0
                for si, c in enumerate(self.count_by_scale):
                    self.row_scale[s0 + k : s0 + k + c] = si
                    k += c
            if cfg.get("stats_scale"):
                self.stats_scales = np.load(ROOT / "data" / "gstats_scales.npy")
                nset = len(DT.load_sets())
                if self.stats_scales.shape != (nset, 3, 54):
                    raise SystemExit(f"gstats_scales shape {self.stats_scales.shape} != {(nset, 3, 54)}")
                print(f"  stats_scale on: fingerprints at 1x/0.5x/0.25x, "
                      f"{int((self.row_scale == 1).sum())} half-scale and "
                      f"{int((self.row_scale == 2).sum())} quarter-scale rows")
        if self.stats_aug:
            baked_p = np.load(POOL / "baked.npy")
            if baked_p.shape != (len(self.setidx),):
                raise SystemExit(f"baked.npy shape {baked_p.shape} != {(len(self.setidx),)}")
            self.pool_baked = baked_p
            baked_s = ROOT / "data" / "gstats_baked_scales.npy"
            if baked_s.exists():
                self.baked_scales = np.load(baked_s)
                if self.baked_scales.shape != (len(DT.load_sets()), 3, 54):
                    raise SystemExit(f"gstats_baked_scales shape {self.baked_scales.shape}")
            print(f"  stats_aug on: the {int(baked_p.mean() * 100)}% of rows drawn from the AO-baked "
                  f"albedo get that image's fingerprint"
                  + ("" if self.baked_scales is not None else " (table missing: plain only)"))
        if stathead is not None:
            raw = torch.from_numpy(np.stack([t[0] for t in (DT.load_thumbs(e) for e in DT.load_sets())])).float()
            self.thumbs32 = torch.nn.functional.adaptive_avg_pool2d(raw.permute(0, 3, 1, 2), 32)
        msp = POOL / "metal_smooth.npy"
        self.msmooth = np.load(msp) if msp.exists() else None
        # per-material "contains metal" label, derived from the pool's own targets
        self.last_gate = None
        if cfg.get("gate"):
            tgt_all = np.load(POOL / "tgt.npy", mmap_mode="r")
            nset = int(self.setidx.max()) + 1
            sums = np.zeros(nset)
            counts = np.zeros(nset)
            for s0 in range(0, len(self.setidx), 65536):
                si = self.setidx[s0 : s0 + 65536]
                np.add.at(sums, si, np.asarray(tgt_all[s0 : s0 + 65536, 2], dtype=np.float64))
                np.add.at(counts, si, 1.0)
            self.has_metal = (sums / np.maximum(counts, 1) > 0.01).astype(np.float32)
            if cfg.get("gate_cont"):
                # supervise the gate against the metalness *prevalence* rather than "contains metal":
                # a binary target saturates the sigmoid, and section 8.20's external failures are all
                # materials where it saturates open. The nine-statistics head already regresses the
                # same quantity with MAE 0.039 over the 384 materials.
                self.has_metal = (sums / np.maximum(counts, 1)).astype(np.float32)
                print(f"  gate_cont on: gate target is the metalness mean "
                      f"(range {self.has_metal.min():.3f}..{self.has_metal.max():.3f}, "
                      f"mean {self.has_metal.mean():.3f})")
        self.bs = bs
        self.rng = np.random.default_rng(seed)
        self.perms = [p.astype(np.int64) for _, p in D.permutations()]
        self.blur_p = cfg.get("blur_p", 0.5)
        self.tint_p = cfg.get("tint_p", 0.5)
        self.hint_p = cfg.get("hint_p", 0.5)
        self.dihedral = cfg.get("dihedral", True)
        # saturation and angular hue: linear colour maps, applied to the samples and to the summary
        self.colour_aug = bool(cfg.get("colour_aug", True))
        self.fast_batch = bool(cfg.get("fast_batch"))
        # flat gather index for each dihedral permutation: the sample block is 223 RGB samples laid out
        # as (223, 3), so permuting samples is a gather of 669 numbers, not a channel permute + copy
        self._flat_perms = []
        for p in self.perms:
            self._flat_perms.append((p[:, None] * 3 + np.arange(3)[None, :]).reshape(-1).astype(np.int64))
        self._zero = np.asarray(D.ZERO_SLOT, dtype=np.int64)

    def _sel(self, n):
        if self.cumw is not None:
            u = self.rng.random(n) * self.cumw[-1]
            return np.sort(self.idx[np.searchsorted(self.cumw, u)])
        return np.sort(self.idx[self.rng.integers(0, len(self.idx), n)])

    def sample_fast(self):
        """Same arithmetic as sample(), with one buffer, one gather per permutation and no torch round trip."""
        n = self.bs
        assert self.blur_p == 0.0, "fast_batch only implements the no-blur recipe"
        sel = self._sel(n)
        d = np.asarray(self.desc[sel], dtype=np.float32)
        t = np.asarray(self.tgt[sel], dtype=np.float32)

        # dihedral: one flat gather over the 669 sample numbers (index order identical to the old path)
        if len(self.perms) > 1 and self.dihedral:
            P = self.rng.integers(0, len(self.perms))
            rgb = d[:, 3:][:, self._flat_perms[P]].reshape(n, 223, 3)
        else:
            self.rng.integers(0, len(self.perms))     # keep the draw order identical
            rgb = d[:, 3:].reshape(n, 223, 3).copy()
        hint = d[:, :3].copy()
        tex_src = rgb.reshape(n, 669).copy() if self.texture else None

        # tint, as a full (n,1,3) multiplier so it is one vectorised multiply instead of a masked copy
        m = self.rng.random(n) < self.tint_p
        tint_v = np.ones((n, 3), dtype=np.float32)
        tint_hi = 1.0 if self.exact_photo else 1.2      # > 1 would saturate the sample
        if m.any():
            tint_v[m] = self.rng.uniform(0.8, tint_hi, size=(int(m.sum()), 3)).astype(np.float32)
        rgb = np.clip(rgb * tint_v[:, None, :], 0.0, 1.0)

        # the original draws a blur mask even at blur_p = 0, so consume it to keep the RNG in step
        _blur = self.rng.random(n) < self.blur_p

        # photometric jitter, same draw order and same bounds as sample()
        gain_v = np.ones(n, dtype=np.float32)
        hue_v = np.zeros(n, dtype=np.float32)
        sat_v = np.ones(n, dtype=np.float32)
        hused = np.zeros(n, dtype=np.float32)
        sused = np.zeros(n, dtype=np.float32)
        if self.expo:
            gain_hi = 1.0 if self.exact_photo else 1.5
            gm = self.rng.random(n) < 0.5
            if gm.any():
                gv = self.rng.uniform(0.55, gain_hi, size=(int(gm.sum()), 1, 1)).astype(np.float32)
                rgb[gm] = np.clip(rgb[gm] * gv, 0.0, 1.0)
                gain_v[gm] = gv[:, 0, 0]
            mm = self.rng.random(n) < 0.5
            if mm.any():
                gam = self.rng.uniform(0.4, 2.5, size=(int(mm.sum()), 1, 1)).astype(np.float32)
                if not self.exact_photo:
                    rgb[mm] = np.clip(np.clip(rgb[mm], 0.0, None) ** gam, 0.0, 1.0)
            if self.colour_aug and not self.exact_photo:
                hm = self.rng.random(n) < 0.5
                if hm.any():
                    hue_v[hm] = np.deg2rad(self.rng.uniform(-25.0, 25.0, size=int(hm.sum())))
                    hused[hm] = 1.0
                sm = self.rng.random(n) < 0.5
                if sm.any():
                    sat_v[sm] = self.rng.uniform(0.4, 1.6, size=int(sm.sum()))
                    sused[sm] = 1.0
            else:
                self.rng.random(n)
                self.rng.random(n)
            amix = colour_matrix(hue_v, hused, sat_v, sused)
            if (hused > 0).any() or (sused > 0).any():
                A = amix.reshape(n, 3, 3)
                rgb = np.clip(np.einsum("bij,bnj->bni", A, rgb), 0.0, 1.0)
        else:
            amix = None

        hint[self.rng.random(n) < self.hint_p] = 0.5

        rgb3 = rgb.reshape(n, 223, 3)
        c = rgb3[:, self._zero, :]                     # (n, 9, 3) the octave centres
        chroma = np.stack([c.max(2) - c.min(2), c[:, :, 0] - c[:, :, 2], c[:, :, 1] - c[:, :, 2]],
                          -1).reshape(n, 27)

        si = self.setidx[sel]
        if self.stats_scales is not None:
            g = np.array(self.stats_scales[si, self.row_scale[sel]], dtype=np.float32)
        else:
            g = np.array(self.gstats[si], dtype=np.float32)
        if self.stats_aug:
            if self.baked_scales is not None:
                gb = np.array(self.baked_scales[si, self.row_scale[sel]], dtype=np.float32)
                g = np.where(self.pool_baked[sel][:, None].astype(bool), gb, g)
            g *= tint_v[:, self.stats_channel]
            np.clip(g, 0.0, 1.0, out=g)          # same [0, 1] ceiling as the samples
            g *= gain_v[:, None]
            np.clip(g, 0.0, 1.0, out=g)
            if amix is not None:
                # the same linear colour map the samples got, on the summary: means exactly, standard
                # deviations through the variances. Gamma and the clips cannot be followed; that
                # residual is measured in work/memo_diag.py rather than assumed away.
                A = amix.reshape(n, 3, 3)
                s = g.reshape(n, 9, 2, 3)
                mean = np.einsum("bij,bnj->bni", A, s[:, :, 0, :])
                var = np.einsum("bij,bnj->bni", A * A, s[:, :, 1, :] ** 2)
                g = np.stack([mean, np.sqrt(np.maximum(var, 1e-8))], 2).reshape(n, 54)

        # 699 columns without a per-set summary (hint + rgb + chroma); the summary block is gone with the
        # 54-number statistics (REPORT 8.28), so this path is only ever asked for that width now
        assert not self.stats, "sample_fast does not build a summary block any more"
        x = np.empty((n, 672 + 27), dtype=np.float32)
        x[:, :3] = hint
        x[:, 3:672] = rgb.reshape(n, 669)
        x[:, 672:699] = chroma
        ms = torch.from_numpy(self.msmooth[sel].astype(np.float32)) if self.msmooth is not None else None
        if getattr(self, "has_metal", None) is not None:
            self.last_gate = torch.from_numpy(self.has_metal[si]).view(-1, 1)
        if self.debug_stats:
            self.last_stats = dict(block=g.copy(), si=si.copy(),
                                   scale=self.row_scale[sel].copy(),
                                   tint=tint_v.copy(), gain=gain_v.copy(),
                                   baked=self.pool_baked[sel].copy())
        return torch.from_numpy(x), torch.from_numpy(t), ms, tex_src

    def sample(self):
        n = self.bs
        if self.cumw is not None:
            u = self.rng.random(n) * self.cumw[-1]
            sel = self.idx[np.searchsorted(self.cumw, u)]
        else:
            sel = self.idx[self.rng.integers(0, len(self.idx), n)]
        # sort once, at the source: the row gathers below (desc, tgt, stats, smooth, thumbs, gate)
        # must all refer to the same row, and unsorted `sel` silently paired the descriptor from
        # sorted sel[j] with the statistics of unsorted sel[j]
        sel = np.sort(sel)
        d = np.asarray(self.desc[sel], dtype=np.float32)
        t = np.asarray(self.tgt[sel], dtype=np.float32)
        if len(self.perms) > 1 and self.dihedral:
            P = self.perms[self.rng.integers(0, len(self.perms))]
            rgb = np.ascontiguousarray(d[:, 3:].reshape(n, 223, 3)[:, P])
        else:
            rgb = d[:, 3:].reshape(n, 223, 3).copy()
        hint = d[:, :3].copy()
        # tint (kept per sample so the fingerprint can be moved the same way)
        tint_v = np.ones((n, 3), dtype=np.float32)
        m = self.rng.random(n) < self.tint_p
        tint_hi = 1.0 if self.exact_photo else 1.2
        if m.any():
            tint = self.rng.uniform(0.8, tint_hi, size=(int(m.sum()), 1, 3)).astype(np.float32)
            rgb[m] = np.clip(rgb[m] * tint, 0.0, 1.0)
            tint_v[m] = tint[:, 0, :]
        tex_src = rgb.reshape(n, 669).copy() if self.texture else None
        # blurred fine 9x9 patch
        m = self.rng.random(n) < self.blur_p
        if m.any():
            k = BLUR
            sub = torch.from_numpy(rgb[m, :81].reshape(-1, 9, 9, 3)).permute(0, 3, 1, 2)
            sub = F.conv2d(F.pad(sub, (2, 2, 0, 0), mode="replicate"), k[None, None, None, :].expand(3, 1, 1, 5), groups=3)
            sub = F.conv2d(F.pad(sub, (0, 0, 2, 2), mode="replicate"), k[None, None, :, None].expand(3, 1, 5, 1), groups=3)
            rgb[m, :81] = sub.permute(0, 2, 3, 1).reshape(-1, 81, 3).numpy()
        # photometric jitter: global gain and gamma, applied identically to all channels.
        # Both are clipped to [0, 1]: the input at inference is an 8-bit image, so a gain can only
        # saturate, and without the clip the jitter fed the model values up to ~1.8 that cannot occur.
        gain_v = np.ones(n, dtype=np.float32)
        hue_v = np.zeros(n, dtype=np.float32)
        sat_v = np.ones(n, dtype=np.float32)
        hused = np.zeros(n, dtype=np.float32)
        sused = np.zeros(n, dtype=np.float32)
        gamma_used = False
        if self.expo:
            gain_hi = 1.0 if self.exact_photo else 1.5
            g = self.rng.random(n) < 0.5
            if g.any():
                gain = self.rng.uniform(0.55, gain_hi, size=(int(g.sum()), 1, 1)).astype(np.float32)
                rgb[g] = np.clip(rgb[g] * gain, 0.0, 1.0)
                gain_v[g] = gain[:, 0, 0]
            g = self.rng.random(n) < 0.5
            if g.any():
                gam = self.rng.uniform(0.4, 2.5, size=(int(g.sum()), 1, 1)).astype(np.float32)
                if not self.exact_photo:
                    rgb[g] = np.clip(np.clip(rgb[g], 0.0, None) ** gam, 0.0, 1.0)
                    gamma_used = True
            if self.colour_aug and not self.exact_photo:
                g2 = self.rng.random(n) < 0.5
                if g2.any():
                    hue_v[g2] = np.deg2rad(self.rng.uniform(-25.0, 25.0, size=int(g2.sum())))
                    hused[g2] = 1.0
                g2 = self.rng.random(n) < 0.5
                if g2.any():
                    sat_v[g2] = self.rng.uniform(0.4, 1.6, size=int(g2.sum()))
                    sused[g2] = 1.0
            else:
                self.rng.random(n)
                self.rng.random(n)
            amix = colour_matrix(hue_v, hused, sat_v, sused)
            if (hused > 0).any() or (sused > 0).any():
                A = amix.reshape(n, 3, 3)
                rgb = np.clip(np.einsum("bij,bnj->bni", A, rgb), 0.0, 1.0)
        else:
            amix = None
        # hint dropout
        hint[self.rng.random(n) < self.hint_p] = 0.5
        d = torch.from_numpy(np.concatenate([hint, rgb.reshape(n, -1)], 1))
        if self.colour:
            d = torch.cat([d, D.colour_feats(d)], 1)
        if self.stats:
            # The 54-number per-set statistics are removed, not deprecated. They are moments: a per-pixel
            # augmentation function cannot be applied to them, so an augmented sample cannot be paired
            # with an augmented summary, and any such sample leaks the unaugmented image into training.
            # See AGENTS.md section 2 and REPORT 8.27. The per-set summary is now an 8x8x3 thumbnail of
            # values (data/thumb8.npy), fed through the same per-pixel chain as the samples.
            raise SystemExit("the 54-number statistics block is gone; use the thumbnail path in "
                             "work/tg_train.py (--model descrconvgate_thumb8hint2)")
            si = self.setidx[sel]
            if self.stats_scales is not None:
                g = np.array(self.stats_scales[si, self.row_scale[sel]], dtype=np.float32)
            else:
                g = np.array(self.gstats[si], dtype=np.float32)
            if self.stats_aug:
                # The same augmentations the descriptor got: AO-baked albedo, per-channel tint, global
                # gain. The pyramid is linear, so a tinted image's octave means and stds are exactly
                # the tint times the untinted ones (verified to 1e-6 in work/aux_aug_check.py), and
                # pool/baked.npy records which rows the pool drew from the AO-baked albedo
                # (work/pool_baked_flag.py replays build_pool's RNG and verifies the replay against
                # the pool rows themselves).
                if self.baked_scales is not None:
                    gb = np.array(self.baked_scales[si, self.row_scale[sel]], dtype=np.float32)
                    g = np.where(self.pool_baked[sel][:, None].astype(bool), gb, g)
                g *= tint_v[:, self.stats_channel]
                np.clip(g, 0.0, 1.0, out=g)      # same [0, 1] ceiling as the samples
                g *= gain_v[:, None]
                np.clip(g, 0.0, 1.0, out=g)
                if amix is not None:
                    A = amix.reshape(n, 3, 3)
                    s = g.reshape(n, 9, 2, 3)
                    mean = np.einsum("bij,bnj->bni", A, s[:, :, 0, :])
                    var = np.einsum("bij,bnj->bni", A * A, s[:, :, 1, :] ** 2)
                    g = np.stack([mean, np.sqrt(np.maximum(var, 1e-8))], 2).reshape(n, 54)
                if gamma_used and not self.warned_gamma:
                    print("  note: gamma jitter is not modelled in the fingerprint (only gain is)")
                    self.warned_gamma = True
                if self.debug_stats:
                    self.last_stats = dict(block=g.copy(), si=si.copy(),
                                           scale=self.row_scale[sel].copy(),
                                           tint=tint_v.copy(), gain=gain_v.copy(),
                                           baked=self.pool_baked[sel].copy())
            d = torch.cat([d, torch.from_numpy(g)], 1)
        ms = torch.from_numpy(self.msmooth[sel].astype(np.float32)) if self.msmooth is not None else None
        if self.texture:
            d = torch.cat([d, D.texture_feats_rgb(torch.from_numpy(tex_src))], 1)
        if self.stathead is not None:
            si = torch.from_numpy(self.setidx[sel].astype(np.int64))
            th = self.thumbs32[si.numpy()]
            with torch.no_grad():
                s9 = self.stathead(th)
            if self.training_dropout and float(torch.rand(1)) < self.training_dropout:
                s9 = self.stat_prior.expand_as(s9)
            self.last_stat_pred = s9
            self.last_stat_tgt = self.out_stats[si]
            d = torch.cat([d, s9], 1)
        if getattr(self, "has_metal", None) is not None:
            self.last_gate = torch.from_numpy(self.has_metal[self.setidx[sel]]).view(-1, 1)
        return d, torch.from_numpy(t), ms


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
    if args.init_ckpt:
        import torch as _t

        ckp = Path(args.init_ckpt)
        ckp = ckp if ckp.is_absolute() else (ROOT / ckp)
        sd = _t.load(ckp)
        sd = sd["state_dict"] if isinstance(sd, dict) and "state_dict" in sd else sd
        model.load_state_dict(sd)
        print(f"  warm-started weights from {ckp}")
    if args.stat_ckpt:
        import torch as _t

        ckp = Path(args.stat_ckpt); ckp = ckp if ckp.is_absolute() else (ROOT / ckp); ck = _t.load(ckp)
        sd = ck["state_dict"] if isinstance(ck, dict) and "state_dict" in ck else ck
        missing = model.stathead.load_state_dict(sd)
        for p_ in model.stathead.parameters():
            p_.requires_grad_(False)
        model.stathead.eval()
        print(f"  loaded frozen statistics head from {args.stat_ckpt} "
              f"(its own full-set MSE {ck.get('train_mse', float('nan')):.6f}) {missing}")
    model.train()

    wtab = load_set_weights() if args.weighted else {}
    if getattr(model, "descriptor_model", False):
        batcher = PoolBatcher(
            train_sets,
            args.bs_pixels,
            args.seed,
            cfg=dict(blur_p=args.blur_p, tint_p=0.5, hint_p=0.5 if model.use_hint else 1.0,
                     dihedral=True, expo=args.expo, gate=getattr(model, "gate_dim", 0) > 0,
                     stat_dropout=getattr(model, "stat_dropout", 0.0),
                     stats_scale=args.stats_scale, stats_aug=args.stats_aug,
                     gate_cont=args.gate_cont),
            stats=getattr(model, "needs_stats", False),
            colour=getattr(model, "needs_colour", False),
            stathead=(model.stats if hasattr(model, "stats") else None),
            texture=getattr(model, "needs_texture", False),
        ) if not args.expo else PoolBatcher(
            train_sets,
            args.bs_pixels,
            args.seed,
            cfg=dict(blur_p=args.blur_p, tint_p=0.5, hint_p=0.5 if model.use_hint else 1.0,
                     dihedral=True, expo=args.expo, gate=getattr(model, "gate_dim", 0) > 0,
                     stat_dropout=getattr(model, "stat_dropout", 0.0),
                     stats_scale=args.stats_scale, stats_aug=args.stats_aug,
                     gate_cont=args.gate_cont),
            stats=getattr(model, "needs_stats", False),
            colour=getattr(model, "needs_colour", False),
            stathead=(model.stats if hasattr(model, "stats") else None),
        )
        if wtab:
            w = set_weight_vector(DT.load_sets(), wtab)[batcher.setidx]
            batcher.cumw = np.cumsum(w / w.sum())
            print(f"  weighted sampling: weights {w.min():.2f}..{w.max():.2f} over {len(batcher.idx)} rows")
        px_per_step = args.bs_pixels
        steps = int(args.budget / px_per_step)
        mon_every = max(1, steps // args.n_monitors)
    else:
        sampler = DT.TrainSampler(train_sets, crop=args.crop, seed=args.seed)
        if wtab:
            w = set_weight_vector(train_sets, wtab)
            sampler.pset = w / w.sum()
            print(f"  weighted sampling: weights {w.min():.2f}..{w.max():.2f}")
        px_per_step = args.bs * args.crop * args.crop
        valid = getattr(model, "valid_out", 0)
        if valid:
            # Models such as BlockUNet emit only the interior the receptive field covers.  Their
            # budget is counted in *supervised* pixels, which is what "pixel presentations" means
            # for the pool models too; the input cost per supervised pixel is much higher.
            if args.crop <= valid:
                raise SystemExit(f"--crop {args.crop} is too small for {args.model}: "
                                 f"it emits crop - {valid}")
            px_per_step = args.bs * (args.crop - valid) ** 2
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
            x, y, ms = batcher.sample()
        else:
            x, y, th = sampler.sample(args.bs)
            model.pad_mode = "circular"
            model._global = None
        opt.zero_grad(set_to_none=True)
        out = model(x) if getattr(model, "descriptor_model", False) else model(x, th)
        if out.shape[-2:] != y.shape[-2:]:
            # BlockUNet emits its valid interior, which is the centre of the crop and is what its
            # output has always been anchored to (see models.BlockUNet.forward).
            oh, ow = out.shape[-2:]
            y0 = (y.shape[-2] - oh) // 2
            x0 = (y.shape[-1] - ow) // 2
            y = y[:, :, y0 : y0 + oh, x0 : x0 + ow]
        l = lossf(out, y)
        if args.stat_lambda and getattr(batcher, "last_stat_pred", None) is not None:
            l = l + args.stat_lambda * F.mse_loss(batcher.last_stat_pred, batcher.last_stat_tgt)
        if args.gate_lambda and getattr(batcher, "last_gate", None) is not None:
            l = l + args.gate_lambda * F.mse_loss(model.gate(x), batcher.last_gate)
        if args.base_metal and getattr(model, "last_base", None) is not None:
            # the pre-gate metalness must be right on its own, not only after the image-level gate
            # scales it: otherwise the gate is the only thing producing metalness and an
            # out-of-distribution gate failure becomes a whole-map failure (section 8.18)
            l = l + args.base_metal * F.mse_loss(model.last_base[:, 2], y[:, 2])
        if args.smooth_metal and ms is not None:
            # coarse-scale metalness target: asks for metalness to be constant over ~4 and ~8 px
            l = l + args.smooth_metal * (
                F.mse_loss(out[:, 2], ms[:, 0]) + F.mse_loss(out[:, 2], ms[:, 1])
            )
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
    p.add_argument("--init_ckpt", default=None, help="warm-start the weights from this checkpoint")
    p.add_argument("--note", default="")
    p.add_argument("--gdim", type=int, default=None)
    p.add_argument("--weighted", action="store_true", help="mix-aware per-set sampling weights")
    p.add_argument("--expo", action="store_true", help="global gain/gamma jitter (illumination)")
    p.add_argument("--exact_photo", action="store_true",
                   help="photometric jitter restricted to ops the 54-number fingerprint can follow "
                        "exactly (tint <= 1, gain <= 1, no gamma, no hue/saturation): every sample then "
                        "carries the fingerprint it actually has, at the cost of the augmentation")
    p.add_argument("--no_colour_aug", action="store_true",
                   help="disable the saturation and angular-hue augmentation")
    p.add_argument("--blur_p", type=float, default=0.5,
                   help="probability of Gaussian-blurring the fine 9x9 patch augmentation")
    p.add_argument("--gate_lambda", type=float, default=0.0, help="weight of the per-material gate loss")
    p.add_argument("--base_metal", type=float, default=0.0,
                   help="weight of the pre-gate metalness loss (makes the trunk identifiable alone)")
    p.add_argument("--stats_scale", action="store_true",
                   help="take the 54-statistics fingerprint from the sample's own scale (1x/0.5x/0.25x)")
    p.add_argument("--stats_aug", action="store_true",
                   help="apply the sample's tint and gain to the 54-statistics fingerprint too")
    p.add_argument("--gate_cont", action="store_true",
                   help="supervise the gate against the metalness prevalence, not 'contains metal'")
    p.add_argument("--stat_lambda", type=float, default=0.0, help="weight of the output-statistics head loss")
    p.add_argument("--stat_ckpt", default=None, help="frozen pre-trained statistics head to condition on")
    p.add_argument("--smooth_metal", type=float, default=0.0,
                   help="weight of the coarse-scale metalness target term")
    return p


if __name__ == "__main__":
    a = get_parser().parse_args()
    if a.tag is None:
        a.tag = a.model
    train(a)






