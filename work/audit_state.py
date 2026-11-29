"""Check every shared artefact a killed run could have damaged."""
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
bad = []


def check_npy(path, expect_shape=None, tail=True, label=""):
    try:
        a = np.load(path, mmap_mode="r")
    except Exception as e:
        bad.append((str(path.name), f"unreadable: {e}"))
        return None
    shape_ok = (expect_shape is None) or (a.shape == tuple(expect_shape))
    info = f"{path.name:26s} shape={str(a.shape):22s}"
    if expect_shape is not None:
        info += f" expected={expect_shape} {'ok' if shape_ok else 'MISMATCH'}"
        if not shape_ok:
            bad.append((path.name, "shape mismatch"))
    if tail and a.ndim >= 1 and a.shape[0] > 10:
        last = np.asarray(a[-1000:])
        first = np.asarray(a[:1000])
        finite = bool(np.isfinite(last.astype(np.float64)).all())
        empty_tail = bool(np.abs(last.astype(np.float64)).sum() == 0 and np.abs(first.astype(np.float64)).sum() != 0)
        info += f"  tail_finite={finite} tail_all_zero={empty_tail}"
        if not finite:
            bad.append((path.name, "non-finite in tail"))
        if empty_tail:
            bad.append((path.name, "tail is all zero (truncated write)"))
    print("  " + info)
    return a


print("== descriptor pool")
check_npy(DATA / "baseline_pool" / "desc.npy", (672000, 672))
check_npy(DATA / "baseline_pool" / "tgt.npy", (672000, 3))
check_npy(DATA / "baseline_pool" / "metal_smooth.npy", (672000, 2))
check_npy(DATA / "baseline_pool" / "set.npy", (672000,), tail=False)

print("== flat sampler cache")
idx = json.loads((DATA / "flat" / "index.json").read_text())
tot = max(v["off"] + v["h"] * v["w"] * 3 for v in idx.values())
check_npy(DATA / "flat" / "albedo.npy", (tot,))
check_npy(DATA / "flat" / "targets.npy", (tot,))
check_npy(DATA / "flat" / "thumbs.npy", (384, 64, 64, 3), tail=False)

print("== small tables")
check_npy(DATA / "out_stats.npy", (384, 9), tail=False)
check_npy(DATA / "gstats.npy", (384, 54), tail=False)

print("== eval descriptor caches")
for f in sorted((DATA / "evaldesc").glob("*.npy")):
    a = check_npy(f, None, tail=True)

print("== stray temp files")
strays = [p for p in DATA.rglob("*") if p.is_file() and (p.suffix in (".tmp", ".part") or p.name.startswith(".tmp"))]
print("  ", strays if strays else "none")

print()
print("PROBLEMS:" if bad else "no problems found")
for name, why in bad:
    print("  ", name, "->", why)
