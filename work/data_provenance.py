"""What is actually in the 384-set training catalogue? Provenance, not assumption.

Groups the sets by their naming convention and file layout, which is the only provenance in the manifest,
and prints counts plus a few examples per group so the composition can be seen rather than assumed.
"""
import collections
import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sets = json.loads((ROOT / "data" / "sets.json").read_text())


def group(e):
    n = e["set"]
    if re.search(r"#[0-9]+K$", n):
        return "ambientCG-style <Name><NNN>#<res>K"
    if n.startswith(("AA", "AHM", "AHT", "AF_")):
        return "A-prefix (hand-paired?)"
    if n.startswith("TX_") or n.startswith("Tx_") or n.startswith("tx_"):
        return "TX/tx prefix"
    if n.startswith("attr_"):
        return "attr_ (attributed photo pair)"
    if re.match(r"^[A-Z][a-z]+[0-9]{2,3}#", n):
        return "other <Name><NNN>#"
    return "other"


g = collections.defaultdict(list)
for e in sets:
    g[group(e)].append(e)
print(f"{len(sets)} sets")
for k, v in sorted(g.items(), key=lambda kv: -len(kv[1])):
    metal = sum(1 for e in v if e["has_metalness"])
    ao = sum(1 for e in v if e["has_ao"])
    print(f"  {k:40s} {len(v):4d} sets   metalness {metal:3d}   ao {ao:3d}")
    print(f"      e.g. {[e['set'] for e in v[:6]]}")

# file layout: ambientCG sets have _Color/_Roughness/_AmbientOcclusion/_Metalness names
suffixes = collections.Counter()
for e in sets:
    for f in e["albedo"]:
        m = re.search(r"_(Color|Albedo|BaseColor|diffuse|Diffuse)", f)
        suffixes[m.group(1) if m else "other"] += 1
print("albedo filename conventions:", dict(suffixes))
dims = collections.Counter((e["width"], e["height"]) for e in sets)
print("top sizes:", dims.most_common(8))
print("aug_albedo present on", sum(1 for e in sets if e["aug_albedo"]), "sets")
