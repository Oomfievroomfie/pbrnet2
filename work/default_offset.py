"""Is the trunk's metalness on an unfamiliar texture just its default?

On the stone wall, replacing any single input block by the training median moves the trunk's metalness by
at most 0.018, which is what a distributed representation looks like - or what a *default* looks like.
Feed the network a generic input (every block at the training median, then at the training mean) and see
what metalness it emits. Then interpolate from that generic input toward a real material and watch how the
output moves.
"""
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "work"))
from pbrnet import data as DT  # noqa: E402
from pbrnet import evaluate as EV  # noqa: E402
from pbrnet import runs as RUN  # noqa: E402
from trunk_attrib import base_of  # noqa: E402

NAMES = ["AA3_cauldron", "Chainmail003#1K", "Fabric075#1K", "AA4_shoe", "Fabric020#1K"]


def main():
    tag = sys.argv[1] if len(sys.argv) > 1 else "r43_ship"
    torch.set_num_threads(6)
    model, cfg = RUN.load_run(tag)
    model.eval()
    splits = DT.make_splits()
    pts = EV.points_for("hold", splits)
    lat = EV._descriptors(pts, "circular", True, model.needs_colour, False, hint=0.5)
    lat = EV.with_stats_head(model, lat, pts)
    row_set = []
    for p in pts:
        row_set += [p["entry"]["set"]] * len(p["tgt"])
    first, rows = {}, []
    for name, row in zip(row_set, lat):
        first.setdefault(name, row)
        rows.append(row)
    arr = np.asarray(rows, dtype=np.float32)
    med = torch.from_numpy(np.median(arr, 0))[None]
    mean = torch.from_numpy(arr.mean(0))[None]

    with torch.no_grad():
        b_med = float(base_of(model, med)[:, 2].mean())
        b_mean = float(base_of(model, mean)[:, 2].mean())
        b_zero = float(base_of(model, torch.zeros(1, 753))[:, 2].mean())
    print(f"{tag}: trunk metalness for a generic input")
    print(f"  every block at the training median -> base {b_med:+.3f}   (gate {float(model.gate(med)[0, 0]):.3f}, "
          f"head {float(model.head9(med[:, 699:753])[0, 2]):.3f})")
    print(f"  every block at the training mean   -> base {b_mean:+.3f}")
    print(f"  all zeros                          -> base {b_zero:+.3f}")
    print(f"  (for reference, the true mean metalness over the 384 materials is "
          f"{np.mean([float((DT.load_arrays(e)[3] > 127).mean()) for e in DT.load_sets()]):.3f})")

    print(f"\n  interpolation from the generic (median) input to each recorded material")
    print(f"  {'material':22s} " + "".join(f"{f'{t:.2f}':>8s}" for t in [0, 0.25, 0.5, 0.75, 1.0]))
    for name in NAMES:
        x = torch.from_numpy(np.asarray(first[name], dtype=np.float32))[None]
        vals = []
        for t in [0.0, 0.25, 0.5, 0.75, 1.0]:
            xt = (1 - t) * med + t * x
            with torch.no_grad():
                vals.append(float(base_of(model, xt)[:, 2].mean()))
        print(f"  {name[:22]:22s} " + "".join(f"{v:+8.3f}" for v in vals))


if __name__ == "__main__":
    main()
