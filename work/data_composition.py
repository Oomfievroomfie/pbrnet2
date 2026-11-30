"""What is actually in the 384 training sets? Group them by naming family and by size."""
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "work"))
from pbrnet import data as DT  # noqa: E402

sets = DT.load_sets()
print(f"{len(sets)} sets")

fam = Counter()
for e in sets:
    n = e["set"]
    if re.match(r"^[A-Za-z][A-Za-z0-9]*_[A-Za-z]{2,}", n):
        fam[n.split("_")[0]] += 1
    elif "#" in n:
        fam["(ambientCG #tag)"] += 1
    else:
        fam["other:" + n[:6]] += 1
print("\nnaming families:")
for k, v in fam.most_common():
    print(f"  {k:22s} {v}")

sizes = Counter()
small = []
for e in sets:
    alb, rough, ao, metal = DT.load_arrays(e)
    w, h = rough.shape[1], rough.shape[0]
    sizes["small (<512)" if min(w, h) < 512 else
          "mid (512-1023)" if min(w, h) < 1024 else "large (>=1024)"] += 1
    if min(w, h) < 512:
        small.append(f"{e['set']} {w}x{h}")
print("\nsize classes:")
for k, v in sizes.most_common():
    print(f"  {k:16s} {v}")
print("small sets:", ", ".join(small[:20]))
print("\nfirst three set entries:")
for e in sets[:3]:
    print("  ", {k: (str(v)[:60]) for k, v in e.items()})
