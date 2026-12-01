"""What the photometric augmentation family is, and whether any member of it maps AM_BP1 onto AM_BP3.

The jitter is a per-sample monotone power/gain:  x -> (clip(x * t_c, 0, 1) * g)^gamma  with
    tint t_c ~ U(0.8, 1.2) per channel, p = 0.5
    gain  g   ~ U(0.55, 1.5),           p = 0.5
    gamma     ~ U(0.7, 1.45),           p = 0.5
(all only under --expo; `exact_photo` narrows t and g to <= 1 and removes gamma).

This fits the best (gain, gamma) - the family's own degrees of freedom, taken to their limit instead of
sampled - and reports the residual against the measured BP1 -> BP3 mapping. If the residual is large, no
widening of the ranges can make the two images' *whole-image summaries* overlap, because the pair differ by
an S-curve (darker shadows, brighter midtones) and a power law can only bend one way.
"""
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "work"))
from pbrnet import data as DT  # noqa: E402

PAIR = ("AM_BP1", "AM_BP3")
GAINS = np.arange(0.40, 1.61, 0.05)
GAMMAS = np.arange(0.50, 1.76, 0.025)


def luma(a):
    return (a.astype(np.float32) / 255.0) @ np.array([0.299, 0.587, 0.114], np.float32)


def main():
    sets = {e["set"]: e for e in DT.load_sets()}
    x = luma(DT.load_arrays(sets[PAIR[0]])[0]).reshape(-1)
    y = luma(DT.load_arrays(sets[PAIR[1]])[0]).reshape(-1)
    print("the family as drawn: tint U(0.8,1.2) p=.5, gain U(0.55,1.5) p=.5, gamma U(0.7,1.45) p=.5")
    print(f"mapping BP1 -> BP3 over {len(x)} pixels, mean |diff| {np.abs(x - y).mean():.4f}")
    print("\n  BP1 luma -> BP3 luma, by BP1 decile (the shape of the difference):")
    edges = np.linspace(0, 1, 11)
    for i in range(10):
        m = (x >= edges[i]) & (x < edges[i + 1])
        if m.sum() < 100:
            continue
        r = y[m].mean() / max(x[m].mean(), 1e-9)
        print(f"    {edges[i]:.1f}-{edges[i+1]:.1f}  n={int(m.sum()):7d}  "
              f"BP1 {x[m].mean():.3f} -> BP3 {y[m].mean():.3f}   ratio {r:.2f}")

    print("\n  best member of the family, searched over the whole plane (wider than the drawn ranges):")
    best = None
    for g in GAINS:
        for gam in GAMMAS:
            pred = np.clip(np.clip(x * g, 0, 1) ** gam, 0, 1)
            e = float(np.abs(pred - y).mean())
            if best is None or e < best[0]:
                best = (e, g, gam)
    e, g, gam = best
    pred = np.clip(np.clip(x * g, 0, 1) ** gam, 0, 1)
    print(f"    gain {g:.2f}, gamma {gam:.3f}: mean |diff| {e:.4f} "
          f"(the images differ by {np.abs(x - y).mean():.4f}; doing nothing gives "
          f"{np.abs(x - y).mean():.4f})")
    print(f"    per decile after the best fit:")
    for i in range(10):
        m = (x >= edges[i]) & (x < edges[i + 1])
        if m.sum() < 100:
            continue
        print(f"      {edges[i]:.1f}-{edges[i+1]:.1f}  BP3 {y[m].mean():.3f}  "
              f"best-fit {pred[m].mean():.3f}  err {abs(y[m].mean() - pred[m].mean()):.3f}")
    # and the same restricted to the ranges actually drawn
    best_drawn = None
    for g in np.arange(0.55, 1.51, 0.05):
        for gam in np.arange(0.70, 1.451, 0.025):
            pred = np.clip(np.clip(x * g, 0, 1) ** gam, 0, 1)
            e2 = float(np.abs(pred - y).mean())
            if best_drawn is None or e2 < best_drawn[0]:
                best_drawn = (e2, g, gam)
    print(f"\n  best inside the drawn ranges: gain {best_drawn[1]:.2f}, gamma {best_drawn[2]:.3f}, "
          f"mean |diff| {best_drawn[0]:.4f}")
    print("  for reference, the pair's own distance is the floor: no monotone power law reaches it")
    return 0


if __name__ == "__main__":
    sys.exit(main())
