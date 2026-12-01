"""Recall inside the operator mask, false metal outside it, and IoU, for two external logs."""
import pathlib
import re
import statistics
import sys

ROOT = pathlib.Path(__file__).resolve().parent.parent
LINE = re.compile(r"^(\S+\.\w{3,4})\s+(\d+x\d+)\s+(.*)$")


def parse(p):
    raw = (ROOT / p).read_bytes()
    text = raw.decode("utf-16-le", "replace") if b"\x00" in raw else raw.decode("utf-8", "replace")
    folder, out = None, {}
    for line in text.splitlines():
        s = line.strip()
        if s.startswith("=== "):
            folder = "nometal" if "nometal" in s else "yesmetal"
            continue
        m = LINE.match(s)
        if not m or folder is None:
            continue
        out[(folder, m.group(1))] = [float(x) for x in m.group(3).split()]
    return out


for arg in sys.argv[1:]:
    tag, path = arg.split("=")
    d = parse(path)
    ks = [k for k in d if k[0] == "yesmetal" and len(d[k]) == 6]
    finite = lambda v: v == v
    rec = [d[k][3] for k in ks if finite(d[k][3])]
    fp = [d[k][4] for k in ks if finite(d[k][4])]
    iou = [d[k][2] for k in ks if finite(d[k][2])]
    print(f"{tag:6s} n={len(ks):2d}  recall@hint1 {statistics.fmean(rec):.3f}  "
          f"fp@hint1 {statistics.fmean(fp):.3f}  IoU@0.5 {statistics.fmean(iou):.3f}")
    for k in sorted(ks, key=lambda k: k[1]):
        print(f"   {k[1][:32]:32s} recall {d[k][3]:.2f} fp {d[k][4]:.2f} mae {d[k][5]:.2f}")
