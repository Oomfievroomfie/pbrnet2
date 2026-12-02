"""Train thumbnail models with PyTorch and evaluate unseen material families."""

import argparse
import hashlib
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from build_pool import COUNT
from pbrnet import data as DT, descriptor as D, infer as INF, models as M, runs as RUN
from pbrnet.material_split import families, split_materials
from thumb_augment import apply_photo, picks

MODELS = ("descrconvgate_thumb8hint2", "descrconvgate_thumb4hint2", "descrconvgate_thumb8prior")


class Pool:
    def __init__(self, sets, train, size, weighted, device):
        root = DT.DATA / "baseline_pool"

        def load(name):
            return np.load(root / f"{name}.npy", mmap_mode="c")

        self.desc, self.target, self.sid, self.baked = map(load, ("desc", "tgt", "set", "baked"))
        meta = json.loads((root / "meta.json").read_text(encoding="utf-8"))
        names = [e["set"] for e in sets]
        per_set = sum(COUNT.values())
        rows = len(sets) * per_set
        if ([m["set"] for m in meta] != names
                or any(m["start"] != i * per_set or m["count"] != per_set for i, m in enumerate(meta))
                or self.desc.shape != (rows, D.DIM) or self.target.shape != (rows, 3)
                or self.baked.shape != (rows,) or not np.isin(self.baked, [0, 1]).all()
                or not np.array_equal(self.sid, np.repeat(np.arange(len(sets)), per_set))):
            raise ValueError("pool and catalogue disagree: rebuild with work/build_pool.py")
        scale = np.tile(np.repeat(np.arange(len(COUNT)), list(COUNT.values())), len(sets))
        self.context_index = (self.sid * len(COUNT) + scale) * 2 + self.baked
        self.thumb = np.load(DT.DATA / f"thumb{size}.npy")
        if self.thumb.shape != (len(sets), len(COUNT), 2, size, size, 3):
            raise ValueError(f"thumbnail table has incompatible shape {self.thumb.shape}")
        self.has_metal = (self.target[:, 2].reshape(len(sets), per_set)
                          .mean(axis=1, dtype=np.float32) > 0.01).astype(np.float32)
        included = np.isin(names, [e["set"] for e in train])
        self.indices = np.flatnonzero(included[self.sid])
        self.perms = [torch.from_numpy(p).to(device) for _, p in D.permutations()]
        self.device = device
        self.desc = torch.from_numpy(self.desc).to(device)
        self.target = torch.from_numpy(self.target).to(device)
        self.thumb = torch.from_numpy(self.thumb.reshape(-1, size * size, 3)).to(device)
        self.has_metal = torch.from_numpy(self.has_metal).to(device)
        self.cumulative = None
        if weighted:
            path = DT.DATA / "set_weight.json"
            if not path.exists():
                raise FileNotFoundError(f"--weighted requires {path}")
            weights = json.loads(path.read_text(encoding="utf-8"))
            w = np.array([weights.get(n, 1.0) for n in names])
            self.cumulative = np.cumsum(w[self.sid[self.indices]])

    def batch(self, rng, n):
        if self.cumulative is None:
            j = rng.integers(len(self.indices), size=n)
        else:
            j = np.searchsorted(self.cumulative, rng.random(n) * self.cumulative[-1])
        sel = np.sort(self.indices[j])
        return (*self.assemble(sel, picks(n, rng, self.perms, 0.5, 0.5, True)), self.sid[sel])

    def assemble(self, sel, augment):
        k, tint, gain, gmask, gamma, drop, matrix = augment
        n = len(sel)

        def on_device(a):
            return torch.from_numpy(a).to(self.device)

        idx = on_device(sel)
        d = self.desc[idx].float()
        # Both blocks receive the identical draw, including the clipping between operations.
        th = self.thumb[on_device(self.context_index[sel])].float()
        rgb = torch.cat([d[:, 3:].reshape(n, -1, 3)[:, self.perms[k]], th], 1)
        rgb.mul_(on_device(tint)[:, None]).clamp_(0, 1)
        rgb.mul_(on_device(gain)[:, None, None]).clamp_(0, 1)
        rgb = torch.bmm(rgb, on_device(matrix).reshape(n, 3, 3).transpose(1, 2)).clamp_(0, 1)
        gam = on_device(np.where(gmask, gamma, 1))
        rgb.pow_(gam[:, None, None])
        hint = torch.where(on_device(drop).bool()[:, None], 0.5, d[:, :3])
        d = torch.cat([hint, rgb[:, :223].reshape(n, -1)], 1)
        x = torch.cat([d, D.colour_feats(d), rgb[:, 223:].reshape(n, -1)], 1)
        return x, self.target[idx].float(), self.has_metal[on_device(self.sid[sel])]


class CrossFittedPrior:
    def __init__(self, archive, names, groups, device):
        fit_names = archive["fit_sets"]
        fold_ids = archive["fold_ids"]
        if fold_ids.shape != fit_names.shape or (fold_ids < 0).any():
            raise ValueError("invalid cross-fitting fold assignments")
        fold_by_group = {}
        by_set = dict(zip(fit_names, fold_ids, strict=True))
        for name, fold in by_set.items():
            if fold_by_group.setdefault(groups[name], fold) != fold:
                raise ValueError(f"family {groups[name]} spans multiple prior folds")
        self.by_set = np.array([by_set.get(name, -1) for name in names])
        self.device = device
        self.heads = [tuple(torch.from_numpy(archive[f"fold{i}_{key}"]).to(device)
                            for key in M.STAT_BUFFER_NAMES) for i in range(int(fold_ids.max()) + 1)]

    @torch.no_grad()
    def __call__(self, thumbnail, set_ids):
        indices = torch.from_numpy(self.by_set[set_ids]).to(self.device)
        priors = torch.stack([M.thumbnail_prior(thumbnail, *head) for head in self.heads], dim=1)
        return priors[torch.arange(len(thumbnail), device=self.device), indices]


def sample_materials(entries, size, points, salt):
    """Draw scattered native-resolution points at neutral hint."""
    for i, entry in enumerate(entries, 1):
        alb, *maps = DT.load_arrays(entry)
        h, w = alb.shape[:2]
        seed = int(DT._h(entry["set"], salt) * (2**32 - 1))
        rng = np.random.default_rng(seed)
        flat = rng.choice(h * w, size=min(points, h * w), replace=False)
        ys, xs = np.divmod(flat, w)
        img = torch.from_numpy(alb).permute(2, 0, 1).float().div_(255)
        pyr = D.build_pyramid(D.extend_img(img[None], "circular"), "circular")
        d = D.sample_exact(pyr, torch.from_numpy(ys), torch.from_numpy(xs), h, w, "circular",
                           torch.full((len(flat),), 0.5))
        th = INF._thumb(img, size).expand(len(flat), -1)
        x = torch.cat([d, D.colour_feats(d), th], 1)
        y = torch.from_numpy(np.stack([m[ys, xs] for m in maps], axis=1)).float().div_(255)
        yield entry, x, y
        if i % 50 == 0:
            print(f"  sampled {i}/{len(entries)} materials", flush=True)


@torch.no_grad()
def evaluate(model, batches, groups, *, details=False):
    model.eval()
    materials = {}
    all_errors = []
    derivatives = []
    dead = []
    regions = {"authored_ao": [], "authored_metalness": []}
    for entry, x, y in batches:
        err = model.predict(x) - y
        p = (model.last_base + 0.1) / 1.2
        derivative = 1.2 * p * (1 - p)
        derivatives.append(derivative.mean(0).cpu().numpy())
        dead.append((derivative < 0.01).float().mean(0).cpu().numpy())
        values = torch.stack((err.abs().mean(0), err.square().mean(0))).cpu().numpy()
        materials.setdefault(groups[entry["set"]], []).append(values)
        all_errors.append(values)
        for key in regions:
            if entry.get(f"has_{key.removeprefix('authored_')}"):
                regions[key].append(values)
    scores = {}
    by_family = {name: np.mean(values, axis=0) for name, values in materials.items()}
    for key, values in {
        "family": list(by_family.values()),
        "material": all_errors,
        **regions,
    }.items():
        if values:
            mae, mse = np.mean(values, axis=0)
            scores[key] = {"count": len(values), "mae": mae.tolist(), "mse": mse.tolist()}
    scores["output_health"] = {
        "mean_pre_gate_derivative": np.mean(derivatives, axis=0).tolist(),
        "fraction_below_0.01": np.mean(dead, axis=0).tolist(),
    }
    if details:
        scores["family_mse"] = {name: errors[1].tolist() for name, errors in by_family.items()}
    return scores


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--model", choices=MODELS, default=MODELS[0])
    ap.add_argument("--head", type=Path, required=True)
    ap.add_argument("--split-seed", type=int, default=0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--all-materials", action="store_true",
                    help="refit a fixed recipe on the full catalogue and save the final checkpoint")
    ap.add_argument("--budget", type=int, default=33_325_056)
    ap.add_argument("--stop-after", type=int, help="save the final state at this step of the full schedule")
    ap.add_argument("--batch-size", type=int, default=32_768)
    ap.add_argument("--monitors", type=int, default=8)
    ap.add_argument("--lr", type=float, default=0.0085)
    ap.add_argument("--threads", type=int, default=6)
    ap.add_argument("--device", choices=("cpu", "cuda"), default="cpu",
                    help="PyTorch uses cuda for both CUDA and ROCm builds")
    ap.add_argument("--weighted", action="store_true")
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--crossfit", action="store_true",
                    help="train with estimates from prior heads fitted without the current family")
    a = ap.parse_args()
    if min(a.batch_size, a.monitors, a.threads) < 1 or a.budget < a.batch_size or a.lr <= 0:
        ap.error("use a positive batch size, monitor count, thread count and learning rate, with a budget of at least one batch")
    steps = round(a.budget / a.batch_size)
    stop = steps if a.stop_after is None else a.stop_after
    if not 1 <= stop <= steps:
        ap.error("--stop-after must be within the scheduled steps")
    torch.set_num_threads(a.threads)
    torch.manual_seed(a.seed)
    device = torch.device(a.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        ap.error("the PyTorch GPU backend is unavailable")
    rng = np.random.default_rng(a.seed)
    sets = DT.load_sets()
    groups = families(sets)
    split = split_materials(sets, groups, a.split_seed)
    monitor_entries = split["val"]
    metric_name = "val"
    if a.all_materials:
        split = {"train": sets, "val": [], "test": []}
        metric_name = "seen_monitor"
    print("partitions", {k: (len(v), len({groups[e["set"]] for e in v})) for k, v in split.items()},
          "(materials, families)", flush=True)
    with np.load(a.head) as head:
        if set(head["fit_sets"]) != {e["set"] for e in split["train"]}:
            raise ValueError("the prior must be fitted only on this run's training families")
        state = {f"sh_{key}": torch.from_numpy(head[key]) for key in M.STAT_BUFFER_NAMES}
        prior = CrossFittedPrior(head, [e["set"] for e in sets], groups, device) if a.crossfit else None
    if a.model == "descrconvgate_thumb8prior":
        # Match every shared initial weight to the 8x8 control, including the gate and output layers.
        initial = RUN.build({"model": MODELS[0]}, state).state_dict()
        model = RUN.build({"model": a.model}, state)
        initial["trunk.0.weight"] = initial["trunk.0.weight"][:, :model.trunk[0].in_features]
        model.load_state_dict(initial)
    else:
        model = RUN.build({"model": a.model}, state)
    model.to(device, memory_format=torch.channels_last)
    if model.sh_mu.numel() != model.thumb_dim:
        raise ValueError("the prior and architecture use different thumbnail sizes")
    size = math.isqrt(model.thumb_dim // 3)
    data = Pool(sets, split["train"], size, a.weighted, device)

    def forward(x, set_ids):
        stats = prior(x[:, 699:], set_ids) if prior is not None else None
        return model(x, prior=stats)

    if a.selftest:
        sel = data.indices[np.linspace(0, len(data.indices) - 1, 32, dtype=int)]
        augment = picks(len(sel), rng, data.perms, 0.5, 0.5, True)
        x, y, gt = data.assemble(sel, augment)
        k, tint, gain, gmask, gamma, drop, matrix = augment
        set_ids = data.sid[sel]
        raw = np.load(DT.DATA / "baseline_pool" / "desc.npy", mmap_mode="r")[sel].astype(np.float32)
        perm = data.perms[k].cpu().numpy()
        expected_rgb = apply_photo(raw[:, 3:].reshape(len(sel), -1, 3)[:, perm],
                                   tint, gain, gmask, gamma, matrix)
        expected_thumb = np.load(DT.DATA / f"thumb{size}.npy").reshape(-1, size * size, 3)
        expected_thumb = apply_photo(expected_thumb[data.context_index[sel]].astype(np.float32),
                                     tint, gain, gmask, gamma, matrix)
        np.testing.assert_allclose(x[:, 3:672].cpu(), expected_rgb.reshape(len(sel), -1), atol=2e-6)
        np.testing.assert_allclose(x[:, 699:].cpu(), expected_thumb.reshape(len(sel), -1), atol=2e-6)
        np.testing.assert_array_equal(x[:, :3].cpu(), np.where(drop[:, None], 0.5, raw[:, :3]))
        out = forward(x, set_ids)
        assert x.shape == (32, model.pre_end) and out.shape == y.shape == (32, 3)
        assert torch.isfinite(out).all() and x[:, 699:].min() >= 0 and x[:, 699:].max() <= 1
        (F.smooth_l1_loss(out, y, beta=0.1) + F.mse_loss(model.last_gate[:, 0], gt)).backward()
        assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters())
        print("32-row training step: NumPy augmentation parity, feature layout and finite gradients OK")
        return

    run = RUN.ROOT / "runs" / a.tag
    run.mkdir(parents=True, exist_ok=False)
    cfg = vars(a) | {
        "head": str(a.head), "head_sha256": hashlib.sha256(a.head.read_bytes()).hexdigest(),
        "n_params": model.n_params, "steps": stop, "schedule_steps": steps, "torch": torch.__version__,
        "split": {k: [e["set"] for e in v] for k, v in split.items()},
    }
    (run / "config.json").write_text(json.dumps(cfg, indent=2), encoding="utf-8")
    print(f"{a.tag}: {model.n_params:,} parameters, {stop} x {a.batch_size:,} pixels", flush=True)
    monitor = [(entry, x.to(device), y.to(device))
               for entry, x, y in sample_materials(monitor_entries, size, 512, f"pbrnet-{metric_name}-v1")]
    opt = torch.optim.Adam(model.parameters(), lr=a.lr)
    warm = max(1, int(0.05 * steps))
    cadence = max(1, round(steps / a.monitors))
    best = float("inf")
    start = time.monotonic()
    model.train()
    with (run / "log.jsonl").open("w", encoding="utf-8") as log:
        for i in range(stop):
            lr = a.lr * (i + 1) / warm if i < warm else (
                0.0001 + 0.5 * (a.lr - 0.0001) * (1 + math.cos(math.pi * (i - warm) / (steps - warm))))
            opt.param_groups[0]["lr"] = lr
            opt.zero_grad(set_to_none=True)
            x, y, gt, set_ids = data.batch(rng, a.batch_size)
            pred = forward(x, set_ids)
            loss = F.smooth_l1_loss(pred, y, beta=0.1) + F.mse_loss(model.last_gate[:, 0], gt)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
            opt.step()
            if (i + 1) % 50 == 0:
                print(f"  {i+1}/{stop} training loss {float(loss.detach()):.4f} "
                      f"at {time.monotonic() - start:.1f}s", flush=True)
            if (i + 1) % cadence == 0 or i + 1 == stop:
                metrics = evaluate(model, monitor, groups)
                record = {"step": i + 1, "pixels": (i + 1) * a.batch_size,
                          "seconds": time.monotonic() - start, "loss": float(loss.detach()), metric_name: metrics}
                print(json.dumps(record), file=log, flush=True)
                mse = metrics["family"]["mse"]
                print(f"  {i+1}/{stop} loss {record['loss']:.4f}, {metric_name} MSE {mse}, "
                      f"{record['seconds']:.1f}s", flush=True)
                score = float(np.mean(mse))
                if not a.all_materials and score < best:
                    best = score
                    torch.save(model.state_dict(), run / "best.pt")
                model.train()
    torch.save(model.state_dict(), run / "last.pt")


if __name__ == "__main__":
    main()
