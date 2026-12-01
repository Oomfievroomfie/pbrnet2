"""Paired per-image comparison of the two arms on the external folder.

Aggregates over 35 and 10 images at a 20 M px budget can move more than the effect being tested, so the
useful read is how many images improved and by how much. The logs are UTF-16 (PowerShell Tee-Object).
"""
import pathlib
import re

ROOT = pathlib.Path(__file__).resolve().parent.parent
LINE = re.compile(r"^(\S+\.\w{3,4})\s+(\d+x\d+)\s+(.*)$")


def parse(path):
    raw = (ROOT / path).read_bytes()
    text = raw.decode("utf-16-le", "replace") if b"\x00" in raw else raw.decode("utf-8", "replace")
    rows = {}
    for line in text.splitlines():
        m = LINE.match(line.strip())
        if not m:
            continue
        try:
            rows[m.group(1)] = [float(x) for x in m.group(3).split()]
        except ValueError:
            continue
    return rows


a = parse("runs/_ext_a_base.txt")
b = parse("runs/_ext_a_plus.txt")
common = [k for k in a if k in b and len(a[k]) == len(b[k])]
print(f"{len(common)} images parsed in both logs "
      f"(base {len(a)}, plus {len(b)})")

for folder, ncol, idx, label in (("no-metal", 2, 0, "mean@0.5"),
                                 ("real-metal", 6, 3, "mae@hint1")):
    ks = [k for k in common if len(a[k]) == ncol]
    if not ks:
        print(f"\n{folder}: no rows with {ncol} columns")
        continue
    d = sorted((b[k][idx] - a[k][idx], k) for k in ks)
    wins = sum(1 for x, _ in d if x < 0)
    print(f"\n{folder}: {len(ks)} images, {label} (lower is better)")
    print(f"  base mean {sum(a[k][idx] for k in ks) / len(ks):.4f}   "
          f"plus mean {sum(b[k][idx] for k in ks) / len(ks):.4f}")
    print(f"  plus better on {wins}/{len(ks)}; median delta {d[len(d) // 2][0]:+.4f}")
    print("  largest changes:")
    for x, k in sorted(d, key=lambda t: -abs(t[0]))[:6]:
        print(f"    {k[:32]:32s} {a[k][idx]:.3f} -> {b[k][idx]:.3f}   ({x:+.3f})")
