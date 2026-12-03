"""Reproducible split for evaluation on unfamiliar material families."""

import hashlib
import re

import numpy as np

from . import data as DT


def family_name(entry):
    name = entry["material"].casefold()
    # A source/batch prefix on the file name is not part of the material's identity. `APHX_` marks the
    # hand-made painting/statue batch whose catalogue names carry no prefix (`painting-20`, `statue2`,
    # `clothedstatue`, `corset`, `head`), and every special case below is written for those names: left on,
    # it silently dissolves the `paintings` and `statues` families into one family per name, which
    # re-partitions six materials and changes the held-out set (REPORT 9). The other prefixes in this
    # dataset (`AAW_`, `AHM_`, `AHT_`, `Wood_`) are part of the material's family name and are left alone.
    if name.startswith("aphx_"):
        name = name[len("aphx_"):]
    if name.startswith("am_bp"):
        return "am_bp"
    if name.startswith("painting-"):
        return "paintings"
    if re.fullmatch(r"statue[n0-9]*|status1|clothedstatue", name):
        return "statues"
    if re.search(r"#\d+k", name):
        # For example, Fabric081A/B and Bricks040#1K/1K2.
        return re.sub(r"(?<=\d)[a-z]?#\d+k\d*$", "", name)
    if name.startswith(("aht_", "ahm_")):
        return re.sub(r"(?:_| )\d+$", "", name)
    return re.sub(r"[ _]?\d+$", "", name)


def families(sets):
    """Keep named variants and identical decoded albedos together."""
    roots = {}

    def root(name):
        while name in roots:
            name = roots[name]
        return name

    by_hash = {}
    keys = []
    for entry in sets:
        family = family_name(entry)
        keys.append(family)
        with np.load(DT.DATA / entry["cache"]) as cached:
            albedo = cached["albedo"]
        digest = hashlib.sha256(str(albedo.shape).encode())
        digest.update(albedo.tobytes())
        previous = by_hash.setdefault(digest.digest(), family)
        a, b = sorted((root(family), root(previous)))
        if a != b:
            roots[b] = a

    return {entry["set"]: root(family) for entry, family in zip(sets, keys, strict=True)}


def split_materials(sets, groups, seed=0):
    canary = groups.get("AM_BP1")
    splits = {key: [] for key in ("train", "val", "test")}
    for entry in sets:
        group = groups[entry["set"]]
        draw = DT._h(group, f"pbrnet-group-v1-{seed}/")
        partition = "train"
        if group != canary:
            partition = "test" if draw < 0.15 else "val" if draw < 0.30 else "train"
        splits[partition].append(entry)
    return splits
