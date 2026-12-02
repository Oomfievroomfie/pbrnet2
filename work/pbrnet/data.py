"""Data access: splits, training crop sampler, evaluation crops."""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parent.parent.parent
# A run may read a different derived-data root (work/build_inputs2.py builds data_plus: data/ plus the
# hand-curated inputs2 sets). The trainer's --data flag sets this before it builds its batches.
DATA = Path(os.environ.get("PBRNET_DATA") or (ROOT / "data"))


def load_sets():
    return json.loads((DATA / "sets.json").read_text())


def load_arrays(entry):
    with np.load(DATA / entry["cache"]) as z:
        return z["albedo"], z["roughness"], z["ao"], z["metalness"]


def load_thumbs(entry):
    with np.load(DATA / entry["cache"]) as z:
        return z["thumb"].astype(np.float32), z["thumb_baked"].astype(np.float32)


# ------------------------------------------------------------------ flat memmap fast path
_FLAT = {}


def _flat():
    """Lazily open the consolidated memmaps built by build_flat.py."""
    if _FLAT:
        return _FLAT
    root = DATA / "flat"
    if not (root / "index.json").exists():
        return None
    _FLAT["index"] = json.loads((root / "index.json").read_text())
    _FLAT["albedo"] = np.load(root / "albedo.npy", mmap_mode="r")
    _FLAT["targets"] = np.load(root / "targets.npy", mmap_mode="r")
    _FLAT["thumbs"] = np.load(root / "thumbs.npy", mmap_mode="r")
    _FLAT["thumbs_baked"] = np.load(root / "thumbs_baked.npy", mmap_mode="r")
    return _FLAT


# ----------------------------------------------------------------------------- splits
def _h(name: str, salt: str) -> float:
    return int(hashlib.sha1((salt + name).encode()).hexdigest()[:8], 16) / 0xFFFFFFFF


QUAL_SETS = [
    "DiamondPlate009#1K",  # metal with metalness map
    "Wood060#1K",  # wood, has AO
    "Fabric056#1K",  # fabric, has AO
]


def make_splits(seed_salt: str = "pbrnet4-v1"):
    """All 384 texture sets are training data.

    There is deliberately no image-level holdout: with 384 sets the categories are uneven (object
    renders, atlas sheets, tiling scans, procedural materials...), so withholding whole sets removes
    whole categories and measures category coverage rather than model quality.  Reference subsets
    are subsets of *samples* instead: the evaluation specs draw deterministic pixel samples from
    every set, with disjoint seeds for the selection and reporting subsets.  See
    `evaluate.SPECS` and section 6/1 of REPORT.md.
    """
    sets = load_sets()
    return {"train": sets, "dev": sets, "holdout": sets, "qual": sets, "all": sets}


# ----------------------------------------------------------------------------- training
SCALE_CHOICES = np.array([1, 2, 4])
SCALE_PROB = np.array([4, 2, 1], dtype=np.float64)
SCALE_PROB = SCALE_PROB / SCALE_PROB.sum()


def _gather(a, y0, x0, sy, sx):
    """Wrap-gather a 2-D (H, W) or 3-D (H, W, C) array."""
    h, w = a.shape[:2]
    iy = (y0 + sy) % h
    ix = (x0 + sx) % w
    if a.ndim == 3:
        return a[iy][:, ix]
    return a[iy][:, ix]


class TrainSampler:
    """Draws (albedo, targets) crop pairs with the shared augmentation policy."""

    def __init__(self, sets, crop=64, seed=0, aug=True, thin=False):
        self.sets = sets
        self.crop = crop
        self.rng = np.random.default_rng(seed)
        self.pset = None
        self.aug = aug
        self.thin = thin  # cache less RAM
        self._cache = {}

    def _arrays(self, i):
        a = self._cache.get(i)
        if a is None:
            a = load_arrays(self.sets[i]) + load_thumbs(self.sets[i])
            if len(self._cache) > 8:
                self._cache.pop(next(iter(self._cache)))
            self._cache[i] = a
        return a

    def _arrays_flat(self, i):
        """Views into the consolidated memmaps: one small read per crop, no per-set file cache."""
        f = _flat()
        e = self.sets[i]
        m = f["index"][e["set"]]
        n = m["h"] * m["w"] * 3
        alb = f["albedo"][m["off"] : m["off"] + n].reshape(m["h"], m["w"], 3)
        t = f["targets"][m["off"] : m["off"] + n].reshape(m["h"], m["w"], 3)
        return alb, t, np.array(f["thumbs"][m["idx"]], dtype=np.float32), np.array(f["thumbs_baked"][m["idx"]], dtype=np.float32)

    def sample(self, k=0):
        n = len(self.sets)
        if self.pset is not None:
            idx = self.rng.choice(n, size=k, p=self.pset)
        else:
            idx = self.rng.integers(0, n, size=k)
        flat = _flat() is not None
        out_a, out_t, out_h = [], [], []
        for j, i in enumerate(idx):
            if flat:
                alb, tg, thumb, thumb_b = self._arrays_flat(int(i))
                rough, ao, metal = tg[..., 0], tg[..., 1], tg[..., 2]
            else:
                alb, rough, ao, metal, thumb, thumb_b = self._arrays(int(i))
            h, w = rough.shape
            s = int(self.rng.choice(SCALE_CHOICES, p=SCALE_PROB)) if self.aug else 1
            C = self.crop
            S = C * s
            y0 = int(self.rng.integers(0, h))
            x0 = int(self.rng.integers(0, w))
            sy = np.arange(S)
            sx = np.arange(S)
            ca = _gather(alb, y0, x0, sy, sx).astype(np.float32) / 255.0
            ct = np.stack(
                [
                    _gather(rough, y0, x0, sy, sx),
                    _gather(ao, y0, x0, sy, sx),
                    _gather(metal, y0, x0, sy, sx),
                ],
                axis=-1,
            ).astype(np.float32) / 255.0

            A = torch.from_numpy(ca).permute(2, 0, 1)[None]
            T = torch.from_numpy(ct).permute(2, 0, 1)[None]
            if s > 1:
                A = F.avg_pool2d(A, s)
                T = F.avg_pool2d(T, s)

            if self.aug:
                baked = self.rng.random() < 0.5
                TH = thumb_b if baked else thumb
                TH = torch.from_numpy(TH).permute(2, 0, 1)[None]
                # dihedral, applied consistently to crop, target and global thumbnail
                if self.rng.random() < 0.5:
                    A, T, TH = torch.flip(A, [-1]), torch.flip(T, [-1]), torch.flip(TH, [-1])
                if self.rng.random() < 0.5:
                    A, T, TH = torch.flip(A, [-2]), torch.flip(T, [-2]), torch.flip(TH, [-2])
                r = int(self.rng.integers(0, 4))
                if r:
                    A = torch.rot90(A, r, [-2, -1])
                    T = torch.rot90(T, r, [-2, -1])
                    TH = torch.rot90(TH, r, [-2, -1])
                # AO-baked albedo substitution
                if baked:
                    A = A * T[:, 1:2]
                # per-channel tint
                if self.rng.random() < 0.5:
                    tint = torch.from_numpy(
                        self.rng.uniform(0.8, 1.2, size=(1, 3, 1, 1)).astype(np.float32)
                    )
                    A = A * tint
                    TH = (TH * tint).clamp(0.0, 1.0)
                A = A.clamp(0.0, 1.0)
            else:
                TH = torch.from_numpy(thumb).permute(2, 0, 1)[None]
            out_a.append(A[0])
            out_t.append(T[0])
            out_h.append(TH[0])
        return torch.stack(out_a), torch.stack(out_t), torch.stack(out_h)


# ----------------------------------------------------------------------------- evaluation
def eval_crops(entry, crop=256, count=3, seed=1234):
    """Deterministic non-overlapping-as-possible crops covering a set."""
    alb, rough, ao, metal = load_arrays(entry)
    h, w = rough.shape
    tgt = np.stack([rough, ao, metal], axis=-1).astype(np.float32) / 255.0
    a = alb.astype(np.float32) / 255.0
    rng = np.random.default_rng(seed)
    crops = []
    for k in range(count):
        y0 = int(rng.integers(0, h))
        x0 = int(rng.integers(0, w))
        sy = np.arange(crop)
        sx = np.arange(crop)
        crops.append((_gather(a, y0, x0, sy, sx), _gather(tgt, y0, x0, sy, sx)))
    return crops

