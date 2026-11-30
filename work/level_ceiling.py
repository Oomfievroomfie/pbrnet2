"""Why a continuous level multiplier fails: the trunk's metalness is bounded above, so a level below 1
caps the product and the target (1.0 on metal pixels) becomes unreachable.

For each material: mean of the trunk's metalness on pixels whose target is metal (`base_hot`), the level
that run applies, and the product it can therefore reach at most. `base` is exactly the metalness at
hint 1 (the override sets the level to 1), so this needs no retraining per rule.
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

TAGS = sys.argv[1].split(",") if len(sys.argv) > 1 else ["r43_ship", "r44_gatecont", "r45_s9gate"]
N = 24


def main():
    torch.set_num_threads(6)
    sets = DT.load_sets()
    # a fixed spread of materials that actually contain metal
    picks = []
    for i, e in enumerate(sets):
        _, _, _, m = DT.load_arrays(e)
        frac = float((m > 127).mean())
        if frac > 0.3:
            picks.append((i, frac))
    picks = picks[:: max(1, len(picks) // N)][:N]
    print(f"{len(picks)} materials with more than 30 % metal pixels, centre 256 crop")

    for tag in TAGS:
        model, cfg = RUN.load_run(tag)
        model.eval()
        rows = []
        for i, frac in picks:
            e = sets[i]
            alb, rough, ao, metal = DT.load_arrays(e)
            H, W = metal.shape
            s = min(256, H, W)
            y0, x0 = (H - s) // 2, (W - s) // 2
            img = torch.from_numpy(alb[y0:y0 + s, x0:x0 + s].astype(np.float32) / 255.0).permute(2, 0, 1)
            gt = metal[y0:y0 + s, x0:x0 + s].astype(np.float32) / 255.0
            with torch.no_grad():
                full = INF.full_map(model, img, mode="circular", tile=512, hint=0.5)[2].numpy()
                base = INF.full_map(model, img, mode="circular", tile=512, hint=1.0)[2].numpy()
            hot = gt > 0.5
            level = float(full[hot].mean() / max(1e-6, base[hot].mean())) if hot.any() else float("nan")
            rows.append((float(base[hot].mean()), level, float(full[hot].mean()),
                         float(np.abs(full - gt).mean())))
        b = np.array([r[0] for r in rows])
        lv = np.array([r[1] for r in rows])
        pr = np.array([r[2] for r in rows])
        mae = np.array([r[3] for r in rows])
        print(f"\n{tag}")
        print(f"  trunk metalness on metal pixels (base): mean {b.mean():.3f}  "
              f"max {b.max():.3f}  (the head's ceiling is 1.1)")
        print(f"  implied level on those materials: median {np.median(lv):.3f}")
        print(f"  product reachable at most: mean {pr.mean():.3f}   target on those pixels is 1.0")
        print(f"  mean |pred - truth| over the crop: {mae.mean():.4f}")
        capped = (b * np.median(lv)) < 0.5
        print(f"  materials where level x base cannot reach 0.5 on metal pixels: "
              f"{int(capped.sum())} of {len(rows)}")


if __name__ == "__main__":
    main()
