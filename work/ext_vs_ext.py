"""Per-image external comparison between two run logs: where one beats the other."""
import pathlib
import re
import sys

ROOT = pathlib.Path(__file__).resolve().parent.parent
LINE = re.compile(r"^(\S+\.\w{3,4})\s+(\d+x\d+)\s+(.*)$")


def parse(p):
    raw = p.read_bytes()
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


a = parse(ROOT / sys.argv[1])
b = parse(ROOT / sys.argv[2])
for folder in ("nometal", "yesmetal"):
    ks = sorted(k for k in a if k[0] == folder and k in b)
    idx = 0 if folder == "nometal" else 5      # level, or mask MAE for the masked images
    d = sorted((b[k][idx] - a[k][idx], k[1]) for k in ks)
    better = sum(1 for x, _ in d if x < -0.005)
    worse = sum(1 for x, _ in d if x > 0.005)
    print(f"\n{folder}: {len(ks)} images, {'level' if idx == 0 else 'mask MAE'}; "
          f"better {better}, worse {worse}")
    print("  biggest improvements:")
    for x, n in d[:5]:
        print(f"    {n[:34]:34s} {a[(folder, n)][idx]:.3f} -> {b[(folder, n)][idx]:.3f}  ({x:+.3f})")
    print("  biggest regressions:")
    for x, n in d[-5:]:
        print(f"    {n[:34]:34s} {a[(folder, n)][idx]:.3f} -> {b[(folder, n)][idx]:.3f}  ({x:+.3f})")
