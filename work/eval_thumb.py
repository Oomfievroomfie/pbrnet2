"""Score thumbnail checkpoints on held-out families and probe BP1/BP3."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from canary import load
from pbrnet import data as DT, descriptor as D, infer as INF, runs as RUN
from pbrnet.material_split import families, split_materials
from train_thumb import evaluate, sample_materials

PAIR = ("AM_BP1", "AM_BP3")


# These are the old magnitude readings of the canary - own gap, swapped gap, mean absolute change when the
# summary is exchanged. They measure how much the summary drives the map, not whether the map reproduces the
# pair; work/canary_background.py is the test (REPORT.md 8.27, 8.33).
@torch.no_grad()
def canary(model, target_points=8192):
    images = []
    for name in PAIR:
        alb, target, background, corners = load(name)
        img = torch.from_numpy(alb).permute(2, 0, 1).float().div_(255)
        images.append((img, target, background, corners))
    thumbs = [INF.image_summary(model, record[0], "circular") for record in images]
    targets, means, responses, held_context, raw_only = [], [], [], [], []
    corner_means = []
    if images[0][2].shape != images[1][2].shape:
        raise ValueError("canary images must share their pixel grid")
    common_background = images[0][2] & images[1][2]
    for i, (img, target, bg, corners) in enumerate(images):
        h, w = bg.shape
        pyr = D.build_pyramid(D.extend_img(img[None], "circular"), "circular")
        means_per_region = []
        for label, region in (("background", common_background), ("corners", corners)):
            flat = np.flatnonzero(region)
            flat = np.random.default_rng(0).choice(flat, min(len(flat), target_points), replace=False)
            ys, xs = np.divmod(flat, w)
            ys, xs = torch.from_numpy(ys), torch.from_numpy(xs)
            desc = D.sample_exact(pyr, ys, xs, h, w, "circular", torch.full((len(ys),), 0.5))
            desc = torch.cat([desc, D.colour_feats(desc)], 1)
            x_own = torch.cat([desc, thumbs[i].expand(len(desc), -1)], 1)
            x_swap = torch.cat([desc, thumbs[1-i].expand(len(desc), -1)], 1)
            own = model.predict(x_own)[:, :2]
            swap = model.predict(x_swap)[:, :2]
            means_per_region.append((own.mean(0), swap.mean(0)))
            if label == "background":
                targets.append(target[:, ys.numpy(), xs.numpy()].mean(1))
                # For fixed pixel neighborhoods, estimate the change caused by swapping the summary.
                responses.append((swap - own).abs().mean(0))
                held_context.append((own if i == 0 else swap).mean(0))
                own_prior = model.head9(thumbs[i]).expand(len(desc), -1)
                raw_swap = model(x_swap, prior=own_prior).clamp(0, 1)[:, :2]
                raw_only.append((raw_swap - own).abs().mean(0))
        means.append(means_per_region[0])
        corner_means.append(means_per_region[1])
    pack = lambda values: [float(v) for v in values]
    return {
        "channels": ["roughness", "ao"],
        "target_gap_bp1_minus_bp3": pack(targets[0] - targets[1]),
        "own_gap": pack(means[0][0] - means[1][0]),
        "swapped_gap": pack(means[0][1] - means[1][1]),
        "fixed_bp1_summary_gap": pack(held_context[0] - held_context[1]),
        "mean_absolute_change_when_swapped": pack(torch.stack(responses).mean(0)),
        "mean_absolute_change_when_only_raw_thumbnail_is_swapped": pack(torch.stack(raw_only).mean(0)),
        "corner_own_gap": pack(corner_means[0][0] - corner_means[1][0]),
    }


def constant_baseline(train, batches, groups):
    group_values = {}
    for entry in train:
        maps = DT.load_arrays(entry)[1:]
        group_values.setdefault(groups[entry["set"]], []).append([m.mean() / 255 for m in maps])
    prediction = torch.from_numpy(np.mean([np.mean(v, axis=0) for v in group_values.values()], axis=0))
    errors = {}
    for entry, _, target in batches:
        mse = (target - prediction).square().mean(0).numpy()
        errors.setdefault(groups[entry["set"]], []).append(mse)
    return {"constant": prediction.tolist(),
            "family_mse": np.mean([np.mean(v, axis=0) for v in errors.values()], axis=0).tolist()}


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("tags", nargs="+")
    ap.add_argument("--which", choices=("best", "last"), default="last")
    ap.add_argument("--partition", choices=("seen", "val", "test", "canary"), default="val")
    ap.add_argument("--split-seed", type=int, default=0)
    ap.add_argument("--threads", type=int, default=6)
    ap.add_argument("--output", type=Path)
    ap.add_argument("--constant-baseline", action="store_true",
                    help="also score a constant equal to the training-family mean")
    a = ap.parse_args()
    torch.set_num_threads(a.threads)
    results = {}
    batches = {}
    if a.partition != "canary":
        sets = DT.load_sets()
        catalogue = {e["set"]: e for e in sets}
        groups = families(sets)
        split = split_materials(sets, groups, a.split_seed)
        key = "train" if a.partition == "seen" else a.partition
    for tag in a.tags:
        model, cfg = RUN.load_run(tag, a.which)
        record = {"checkpoint": a.which, "canary": canary(model)}
        if a.partition != "canary":
            entries = split[key]
            if a.partition == "seen" and "split" in cfg:
                entries = [catalogue[n] for n in cfg["split"]["train"]]
            if "split" in cfg and cfg["split"][key] != [e["set"] for e in entries]:
                raise ValueError(f"{tag}: requested partition disagrees with training config")
            size = round((model.thumb_dim / 3) ** 0.5)
            cache_key = (size, tuple(e["set"] for e in entries))
            if cache_key not in batches:
                batches[cache_key] = list(sample_materials(entries, size, 2048, f"pbrnet-{a.partition}-v1"))
            record[a.partition] = evaluate(model, batches[cache_key], groups, details=bool(a.output))
            record["training_families_excluded"] = "split" in cfg and key != "train"
        results[tag] = record
        summary = dict(record)
        if a.partition != "canary":
            summary[a.partition] = {k: v for k, v in record[a.partition].items() if k != "family_mse"}
        print(tag, json.dumps(summary), flush=True)
    if a.constant_baseline and a.partition != "canary":
        baseline = constant_baseline(split["train"], next(iter(batches.values())), groups)
        results["training_family_mean"] = baseline
        print("training_family_mean", json.dumps(baseline), flush=True)
    if a.output:
        a.output.write_text(json.dumps(results, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
