"""Is the per-pixel metalness identifiable on its own, or does the gate do all the work?

metalness = base(x) * gate(statistics, hint).  At hint = 1 the override makes the gate exactly 1, so the
map *is* the trunk's raw opinion - no gate.  Compare that against the true metalness over all 384
training materials: if the raw opinion tracks the target, the gate is a calibration; if it does not,
the gate is the only thing producing metalness and an out-of-distribution gate failure is fatal.
"""
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "work"))
from pbrnet import data as DT  # noqa: E402
from pbrnet import infer as INF  # noqa: E402
from pbrnet import runs as RUN  # noqa: E402

TAG = sys.argv[1] if len(sys.argv) > 1 else "r33_stat9hint2"
LIMIT = int(sys.argv[2]) if len(sys.argv) > 2 else 0


def pearson(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    return float(((a - a.mean()) * (b - b.mean())).sum() /
                 max(1e-12, np.sqrt(((a - a.mean()) ** 2).sum() * ((b - b.mean()) ** 2).sum())))


def main():
    torch.set_num_threads(6)
    model, cfg = RUN.load_run(TAG)
    model.eval()
    print(f"{TAG}: {cfg['model']}, {model.n_params:,} params")
    sets = DT.load_sets()
    if LIMIT:
        sets = sets[:LIMIT]

    rows = []
    for i, e in enumerate(sets):
        alb, rough, ao, metal = DT.load_arrays(e)
        H, W = metal.shape
        s = min(1024, H, W)
        y0, x0 = (H - s) // 2, (W - s) // 2
        img = torch.from_numpy(alb[y0:y0 + s, x0:x0 + s].astype(np.float32) / 255.0).permute(2, 0, 1)
        gt_m = float((metal[y0:y0 + s, x0:x0 + s].astype(np.float32) / 255.0).mean())
        gt_r = float((rough[y0:y0 + s, x0:x0 + s].astype(np.float32) / 255.0).mean())
        # coarse_map returns [3, ny, nx] in r/ao/m order: metalness is channel 2, NOT channel 0.
        coarse = INF.coarse_map(model, img, stride=8, hint=1.0)
        assert coarse.shape[0] == 3, coarse.shape
        m1 = coarse[2].mean().item()
        m05 = INF.coarse_map(model, img, stride=8, hint=0.5)[2].mean().item()
        r1 = coarse[0].mean().item()
        rows.append((e["set"], gt_m, gt_r, m1, m05))
        if (i + 1) % 32 == 0:
            print(f"  {i + 1}/{len(sets)}")

    name = np.array([r[0] for r in rows])
    gt_m = np.array([r[1] for r in rows])
    gt_r = np.array([r[2] for r in rows])
    base = np.array([r[3] for r in rows])
    gated = np.array([r[4] for r in rows])

    print(f"\nmaterials: {len(rows)}   mean target metalness {gt_m.mean():.3f}")
    print(f"corr(base metalness, target metalness)  = {pearson(base, gt_m):.3f}")
    print(f"corr(gated metalness, target metalness) = {pearson(gated, gt_m):.3f}")
    print(f"corr(base metalness, target roughness)  = {pearson(base, gt_r):.3f}")
    print(f"base metalness: mean {base.mean():.3f}  median {np.median(base):.3f}  "
          f"min {base.min():.3f}  max {base.max():.3f}")
    non = gt_m <= 0.01
    print(f"\n{non.sum()} materials with no metal at all:")
    print(f"  base metalness  mean {base[non].mean():.3f}  median {np.median(base[non]):.3f}  "
          f"frac>0.25 {float((base[non] > 0.25).mean()):.2f}")
    print(f"  gated metalness mean {gated[non].mean():.3f}")
    met = gt_m >= 0.5
    print(f"\n{met.sum()} materials that are mostly metal:")
    print(f"  base metalness  mean {base[met].mean():.3f}")
    print(f"  gated metalness mean {gated[met].mean():.3f}")
    order = np.argsort(base[non])[::-1][:12]
    print("\nhighest base metalness among non-metal materials (the gate is hiding these):")
    for k in order:
        print(f"  {name[non][k]:32s} base {base[non][k]:.3f}  gated {gated[non][k]:.3f}")

    out = ROOT / "look" / "newtest" / "base_identify.npy"
    np.save(out, np.array(rows, dtype=object), allow_pickle=True)
    print("wrote", out)


if __name__ == "__main__":
    main()
