"""Does the model know *where* the metal is, or only whether the material is metal on average?

The map is compared as a mask: IoU between (prediction > 0.5) and (truth > 0.5), over the materials whose
truth metal mask actually has both classes. Crucially this predicts the crop with the *whole material's*
statistics (the numbers training and `evaluate.py` use), because the gate's whole input is that vector.

Baselines: a constant all-metal map scores its own metal fraction in IoU, so anything at or below the
truth fraction is not a mask, it is a per-material switch.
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
from pbrnet import statpredict as SP  # noqa: E402

TAG = sys.argv[1] if len(sys.argv) > 1 else "r33_stat9hint2"
WHICH = sys.argv[2] if len(sys.argv) > 2 else "best"
CROP = 320
OUT = ROOT / "look" / "newtest"
OUT.mkdir(parents=True, exist_ok=True)


def iou(a, b):
    union = np.logical_or(a, b).sum()
    return float(np.logical_and(a, b).sum()) / float(union) if union else float("nan")


def main():
    torch.set_num_threads(6)
    model, cfg = RUN.load_run(TAG, which=WHICH)
    model.eval()
    gstats = np.load(ROOT / "data" / "gstats.npy")
    print(f"{TAG}/{WHICH}: {cfg['model']}, {model.n_params:,} params")
    rows = []
    for i, e in enumerate(DT.load_sets()):
        alb, rough, ao, metal = DT.load_arrays(e)
        H, W = metal.shape
        img_full = torch.from_numpy(alb.astype(np.float32) / 255.0).permute(2, 0, 1)
        stats = torch.from_numpy(gstats[i])[None]
        s = min(CROP, H, W)
        y0, x0 = (H - s) // 2, (W - s) // 2
        sub = img_full[:, y0:y0 + s, x0:x0 + s]
        gt = metal[y0:y0 + s, x0:x0 + s].astype(np.float32) / 255.0
        with torch.no_grad():
            pred = SP.predict_with_stats(model, sub, stats, hint=0.5)[2].numpy()
            gate = SP.gate_with_stats(model, sub, stats, hint=0.5)
        hot = gt > 0.5
        frac = float(hot.mean())
        if 0.02 < frac < 0.98:
            rows.append((e["set"], frac, iou(pred > 0.5, hot),
                         float(np.abs(pred - gt).mean()), float(pred.mean()), gate))
        if (i + 1) % 64 == 0:
            print(f"  {i + 1}/384", flush=True)

    name = np.array([r[0] for r in rows])
    frac = np.array([r[1] for r in rows])
    got = np.array([r[2] for r in rows])
    mae = np.array([r[3] for r in rows])
    pmean = np.array([r[4] for r in rows])
    gate = np.array([r[5] for r in rows])
    print(f"\n{len(rows)} materials whose centre {CROP} crop has a mixed metal mask "
          f"(metal fraction {frac.min():.2f}..{frac.max():.2f})")
    print(f"IoU(pred>0.5, truth>0.5): mean {got.mean():.3f}  median {np.median(got):.3f}  "
          f"min {got.min():.3f}  max {got.max():.3f}")
    print(f"a constant all-metal map scores the truth fraction: mean {frac.mean():.3f}")
    print(f"how many beat that constant: {int((got > frac).sum())}/{len(rows)}")
    print(f"mean |pred - truth| over these materials: {mae.mean():.4f}")
    print(f"predicted metal mean {pmean.mean():.3f} vs true {frac.mean():.3f}")
    print(f"gate: mean {gate.mean():.3f}  closed (<0.1) on {int((gate < 0.1).sum())} of {len(rows)}")

    order = np.argsort(got)[::-1]
    print("\nbest:")
    for k in order[:10]:
        print(f"  {name[k]:32s} frac {frac[k]:.2f}  IoU {got[k]:.2f}  MAE {mae[k]:.3f}  gate {gate[k]:.3f}")
    print("worst:")
    for k in order[-10:]:
        print(f"  {name[k]:32s} frac {frac[k]:.2f}  IoU {got[k]:.2f}  MAE {mae[k]:.3f}  gate {gate[k]:.3f}")
    (OUT / f"metal_structure_{TAG}_{WHICH}.txt").write_text("\n".join(
        f"{n}\t{f:.4f}\t{g:.4f}\t{m:.4f}\t{p:.4f}\t{gg:.4f}" for n, f, g, m, p, gg in rows) + "\n",
        encoding="utf-8")


if __name__ == "__main__":
    main()
