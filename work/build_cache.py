"""Build a uint8 cache of every texture set: albedo / roughness / ao / metalness.

The set list is the directory. `inputs/` is one flat directory of files named `<base>_<role>.<ext>` with
role in {Color, Roughness, AmbientOcclusion, Metalness}; the base is the set. There is no catalogue, no
inventory file and no grouping heuristic, because the naming rule is complete and unambiguous - a stored
set list is a second source of truth that can silently disagree with the files, and one did: three
materials whose metalness map was spelled with a different capital letter were trained for months with
metalness pinned to zero, and no file could contradict the list.

`<name>_<tag>-JPG` is folded to `<name>#<tag>` so the set names this repo has always used are unchanged.
Missing AO -> 255 and missing metalness -> 0, which is the reference description's documented handling of
absent maps; the counts are printed every run so the size of that substitution is visible.

Anything that does not fit the rule stops the build and is listed: an unparsed filename, a file attached
to no set, an ambiguous duplicate, a material with no albedo or no roughness, a map whose pixel size
differs from its albedo's, or two materials whose names differ only by case.
"""
import argparse
import json
import re
from collections import defaultdict
from pathlib import Path

import numpy as np
from PIL import Image
import torch

ROOT = Path(__file__).resolve().parent.parent
INPUTS = ROOT / "inputs"
CACHE = ROOT / "data" / "cache"

ROLES = [                          # longest first
    ("ambientocclusion", "ao"),
    ("metalness", "metalness"),
    ("roughness", "roughness"),
    ("color", "albedo"),
]
TAG = re.compile(r"_(1K2|1K|2K|4K|8K)(?:-JPG)?", re.I)


def parse(stem):
    """(set_name, role) from `<base>_<role>`, or None. The base is everything before that last `_role`."""
    low = stem.lower()
    for word, kind in ROLES:
        if low.endswith("_" + word):
            base = stem[: -len(word) - 1]
            if not base:
                return None
            return TAG.sub(lambda m: "#" + m.group(1), base, count=1), kind
    return None


def scan():
    """Group inputs/ into sets, and return (sets, defects). Nothing is dropped silently."""
    groups = defaultdict(lambda: defaultdict(list))
    defects = []
    unknown, unattached = [], []
    for p in sorted(INPUTS.iterdir()):
        if not p.is_file():
            continue
        r = parse(p.stem)
        if r is None:
            unknown.append(p.name)
            continue
        groups[r[0]][r[1]].append(p.name)

    by_case = defaultdict(set)
    for name in groups:
        by_case[name.casefold()].add(name)
    for folded, spellings in by_case.items():
        if len(spellings) > 1:
            defects.append("names differ only by case: " + " / ".join(sorted(spellings)))

    sets = []
    for name in sorted(groups):
        d = groups[name]
        row = {"set": name}
        for kind in ("albedo", "roughness", "ao", "metalness"):
            fs = sorted(d.get(kind, []))
            if len(fs) > 1:
                defects.append(f"{name}: {len(fs)} {kind} files {fs}")
            row[kind] = fs[:1]
        row["aug_albedo"] = []
        row["material"] = re.sub(r"_1K2$", "", re.sub(r"_Aug$", "", name))
        for kind in ("albedo", "roughness", "ao", "metalness"):
            for f in row[kind]:
                if not (INPUTS / f).is_file():
                    defects.append(f"{name}: {kind} file {f} is listed but not on disk")
        for kind in ("albedo", "roughness"):
            if not row[kind]:
                defects.append(f"{name}: no {kind} map, so it cannot be a training set "
                               f"(has {sorted(d)})")
        if row["albedo"]:
            with Image.open(INPUTS / row["albedo"][0]) as im:
                size = im.size
            for kind in ("roughness", "ao", "metalness"):
                for f in row[kind]:
                    with Image.open(INPUTS / f) as im:
                        if im.size != size:
                            defects.append(f"{name}: albedo is {size} but {kind} {f} is {im.size}")
        sets.append(row)

    attached = {f for r in sets for k in ("albedo", "roughness", "ao", "metalness") for f in r[k]}
    for p in sorted(INPUTS.iterdir()):
        if p.is_file() and p.name not in attached:
            unattached.append(p.name)
    for f in unattached:
        defects.append(f"attached to no set: {f}")
    for f in unknown:
        defects.append(f"does not match <base>_<role>: {f}")
    return sets, defects


def load_rgb(name):
    return np.asarray(Image.open(INPUTS / name).convert("RGB"), dtype=np.uint8)


def load_gray(name):
    return np.asarray(Image.open(INPUTS / name).convert("L"), dtype=np.uint8)


def resize_to(arr, hw):
    return np.asarray(Image.fromarray(arr).resize((hw[1], hw[0]), Image.BILINEAR), dtype=np.uint8)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--dry-run", action="store_true", help="scan and report, write nothing")
    a = ap.parse_args()

    sets, defects = scan()
    n_files = sum(1 for p in INPUTS.iterdir() if p.is_file())
    usable = [r for r in sets if r["albedo"] and r["roughness"]]
    n_ao = sum(1 for r in usable if r["ao"])
    n_met = sum(1 for r in usable if r["metalness"])
    print(f"inputs/ {n_files} files  ->  {len(sets)} materials, {len(usable)} usable as sets")
    print(f"  with AO {n_ao}, of which {len(usable) - n_ao} get the 1.0 replacement")
    print(f"  with metalness {n_met}, of which {len(usable) - n_met} get the 0.0 replacement "
          f"and a hint of 0.0 by that rule")
    if a.dry_run:
        for d in defects:
            print("  DEFECT:", d)
        print(f"{len(defects)} defect(s)")
        return 0 if not defects else 1
    # Decode every attached file BEFORE writing anything: a truncated image used to stop the build
    # halfway through, leaving a mixed cache behind (REPORT.md section 9).
    for r in usable:
        for kind in ("albedo", "roughness", "ao", "metalness"):
            for f in r[kind]:
                try:
                    with Image.open(INPUTS / f) as im:
                        im.load()
                except Exception as exc:
                    defects.append(f"{r['set']}: {kind} {f} does not decode ({type(exc).__name__}: {exc})")

    if defects:
        print(f"\n{len(defects)} DEFECT(S) - the build is stopped, nothing was written:")
        for d in defects:
            print("  ", d)
        raise SystemExit("fix the files; the dataset is derived from them, not from a list")

    CACHE.mkdir(parents=True, exist_ok=True)
    kept = []
    for r in usable:
        alb = load_rgb(r["albedo"][0])
        h, w = alb.shape[:2]
        rough = load_gray(r["roughness"][0])
        ao = load_gray(r["ao"][0]) if r["ao"] else np.full((h, w), 255, np.uint8)
        metal = load_gray(r["metalness"][0]) if r["metalness"] else np.zeros((h, w), np.uint8)
        entry = dict(r)
        entry.update(
            height=h, width=w, has_ao=bool(r["ao"]), has_metalness=bool(r["metalness"]),
            cache=str(Path("cache") / (r["set"].replace("#", "__") + ".npz")),
        )
        out = CACHE / (r["set"].replace("#", "__") + ".npz")
        TH = 64                                         # 64x64 whole-texture thumbnail (global view input)
        at = torch.from_numpy(alb.astype(np.float32) / 255.0).permute(2, 0, 1)[None]
        aot = torch.from_numpy((ao.astype(np.float32) / 255.0)[None, None])
        np.savez(
            out,
            albedo=alb, roughness=rough, ao=ao, metalness=metal,
            thumb=torch.nn.functional.adaptive_avg_pool2d(at, TH)[0].permute(1, 2, 0)
                  .numpy().astype(np.float16),
            thumb_baked=torch.nn.functional.adaptive_avg_pool2d(at * aot, TH)[0].permute(1, 2, 0)
                        .numpy().astype(np.float16),
        )
        kept.append(entry)
        if len(kept) % 50 == 0:
            print(f"  cached {len(kept)}/{len(usable)}", flush=True)

    (ROOT / "data" / "sets.json").write_text(json.dumps(kept, indent=1))
    print(f"cached {len(kept)} sets -> data/sets.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
