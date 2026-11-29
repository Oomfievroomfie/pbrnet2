"""Scan inputs/, group image files into texture sets, report availability."""
import json
import re
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
INPUTS = ROOT / "inputs"

MAPS = {
    "Color": "albedo",
    "Roughness": "roughness",
    "AmbientOcclusion": "ao",
    "Metalness": "metalness",
}
# order matters: longer names first
SUFFIXES = [
    ("_AmbientOcclusion", "ao"),
    ("_Metalness", "metalness"),
    ("_Roughness", "roughness"),
    ("_Color", "albedo"),
]


def parse(stem: str):
    """Return (set_name, map_kind, is_aug) or None."""
    m = re.search(r"_(1K2|1K)?-?JPG_(Aug_)?(AmbientOcclusion|Metalness|Roughness|[Cc]olor)$", stem)
    if not m:
        # fall back: trailing map name
        for suf, kind in SUFFIXES:
            if stem.lower().endswith(suf.lower()):
                base = stem[: -len(suf)]
                return base, kind, False
        return None
    tag, aug, mapname = m.group(1), m.group(2), m.group(3)
    base = stem[: m.start()]
    if tag:
        base = f"{base}#{tag}"
    return base, MAPS[mapname], bool(aug)


def main():
    sets = defaultdict(dict)
    unknown = []
    for p in sorted(INPUTS.iterdir()):
        if not p.is_file():
            continue
        r = parse(p.stem)
        if r is None:
            unknown.append(p.name)
            continue
        base, kind, aug = r
        key = (base, "aug" if aug else "raw")
        sets[key][kind] = p.name

    # group aug variants onto the raw set of the same base name
    merged = {}
    for (base, variant), d in sets.items():
        if base not in merged:
            merged[base] = {"base": base}
        entry = merged[base]
        if variant == "raw":
            entry.update(d)
        else:
            for k, v in d.items():
                entry["aug_" + k] = v

    rows = []
    for base, entry in sorted(merged.items()):
        rows.append(
            {
                "set": base,
                "albedo": [entry["albedo"]] if "albedo" in entry else [],
                "roughness": [entry["roughness"]] if "roughness" in entry else [],
                "ao": [entry["ao"]] if "ao" in entry else [],
                "metalness": [entry["metalness"]] if "metalness" in entry else [],
                "aug_albedo": [entry["aug_albedo"]] if "aug_albedo" in entry else [],
                # canonical material name (strips 1K2-style variant suffixes) for split grouping
                "material": re.sub(r"_1K2$", "", base),
            }
        )

    usable = [r for r in rows if r["albedo"] and r["roughness"]]
    print(f"parsed sets: {len(rows)}   usable (albedo+roughness): {len(usable)}")
    print(f"unknown files: {len(unknown)} {unknown[:10]}")
    n_ao = sum(1 for r in usable if r["ao"])
    n_met = sum(1 for r in usable if r["metalness"])
    n_aug = sum(1 for r in usable if r["aug_albedo"])
    print(f"with AO: {n_ao}   with metalness: {n_met}  with aug_albedo: {n_aug}")
    mats = defaultdict(list)
    for r in usable:
        mats[r["material"]].append(r["set"])
    multi = {k: v for k, v in mats.items() if len(v) > 1}
    print(f"materials: {len(mats)}  with >1 set: {len(multi)} {list(multi.items())[:6]}")
    out = ROOT / "data" / "inventory.json"
    out.parent.mkdir(exist_ok=True, parents=True)
    out.write_text(json.dumps(rows, indent=1))
    print("wrote", out)


if __name__ == "__main__":
    main()
