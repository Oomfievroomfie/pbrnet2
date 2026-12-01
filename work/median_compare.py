"""Medians across seeds for the two arms, from curve.json and the external logs.

Usage: python work/median_compare.py <prefix> [prefix2 ...]
  prefix `s` for the 20 M px arms (s0_base ...), `m` for the 120 M px arms (m0_base ...).
"""
import json
import pathlib
import re
import statistics
import sys

ROOT = pathlib.Path(__file__).resolve().parent.parent
LINE = re.compile(r"^(\S+\.\w{3,4})\s+(\d+x\d+)\s+(.*)$")


def curve(tag):
    p = ROOT / "runs" / tag / "curve.json"
    if not p.exists():
        return None
    c = json.loads(p.read_text())
    return min(r["mse_all"] for r in c), c[-1]["px"]


def external(tag):
    p = ROOT / "runs" / f"_ext_{tag}.txt"
    if not p.exists():
        return None
    raw = p.read_bytes()
    text = raw.decode("utf-16-le", "replace") if b"\x00" in raw else raw.decode("utf-8", "replace")
    folder, out = None, {"no-metal": [], "real-metal": []}
    for line in text.splitlines():
        s = line.strip()
        if s.startswith("=== "):
            folder = "no-metal" if "nometal" in s else "real-metal"
            continue
        m = LINE.match(s)
        if not m or folder is None:
            continue
        nums = [float(x) for x in m.group(3).split()]
        if folder == "no-metal" and len(nums) == 2:
            out["no-metal"].append(nums[0])                 # predicted level at hint 0.5
        elif folder == "real-metal" and len(nums) == 6:
            out["real-metal"].append(nums[0])               # predicted level at hint 0.5
            out.setdefault("metal-mask", []).append(nums[5])  # mae against the operator mask
    return {k: (statistics.fmean(v) if v else float("nan")) for k, v in out.items()}


plus_prefix = sys.argv[1] if len(sys.argv) > 1 else "s"
base_prefix = sys.argv[2] if len(sys.argv) > 2 else plus_prefix
for prefix in [None]:
    print(f"=== plus arm prefix {plus_prefix}, base arm prefix {base_prefix}")
    rows = {"base": [], "plus": []}
    for seed in (0, 1, 2):
        for arm, pre in (("base", base_prefix), ("plus", plus_prefix)):
            tag = f"{pre}{seed}_{arm}"
            c, e = curve(tag), external(tag)
            if c is None or e is None:
                print(f"  {tag}: missing")
                continue
            rows[arm].append((seed, c[0], e["no-metal"], e["real-metal"], e["metal-mask"]))
            print(f"  {tag}: monitor {c[0]:.5f}  no-metal level {e['no-metal']:.3f}  "
                  f"metal level {e['real-metal']:.3f}  metal mask MAE {e['metal-mask']:.3f}  "
                  f"({c[1] / 1e6:.0f} M px)")
    print(f"  {'metric':14s} {'base median':>12s} {'plus median':>12s} {'delta':>8s} {'seeds better':>12s}")
    for i, name in ((1, "monitor"), (2, "no-metal level"), (3, "metal level"), (4, "metal mask MAE")):
        b = [r[i] for r in rows["base"]]
        p = [r[i] for r in rows["plus"]]
        if not b or not p:
            continue
        mb, mp = statistics.median(b), statistics.median(p)
        better = sum(1 for x, y in zip(b, p) if y < x)
        print(f"  {name:14s} {mb:12.5f} {mp:12.5f} {mp - mb:+8.5f} {better:>8d}/3")
