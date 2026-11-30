"""How much independent information is actually in the 54 numbers, and which half does the model read?

The means are averages over box-downscaled copies, and box averaging preserves the mean, so the 27 mean
features should be nearly the same number 27 times. If so, the fingerprint is really "colour + a
contrast-versus-scale profile", which is exactly what a per-material classifier can memorise and exactly
what should fail on an unfamiliar material whose colour/contrast overlaps another class.
"""
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "work"))
from pbrnet import data as DT  # noqa: E402

g = np.load(ROOT / "data" / "gstats.npy")          # (384, 54)
labels = [f"L{j // 6}.{'rgb'[j % 3]}.{'std' if (j % 6) >= 3 else 'mean'}" for j in range(54)]


def corr(a, b):
    return float(np.corrcoef(a, b)[0, 1])


print("correlation between the level-0 mean and the same channel's mean at each level")
for c in range(3):
    vals = [corr(g[:, c], g[:, lv * 6 + c]) for lv in range(9)]
    print(f"  channel {'rgb'[c]}: " + " ".join(f"{v:+.4f}" for v in vals))

print("\ncorrelation between adjacent-level stds (same channel)")
for c in range(3):
    vals = [corr(g[:, lv * 6 + 3 + c], g[:, (lv + 1) * 6 + 3 + c]) for lv in range(8)]
    print(f"  channel {'rgb'[c]}: " + " ".join(f"{v:+.4f}" for v in vals))

print("\nhow many numbers survive a 0.99-correlation merge?")
keep = []
for j in range(54):
    if all(abs(corr(g[:, j], g[:, k])) < 0.99 for k in keep):
        keep.append(j)
print(f"  {len(keep)} of 54 are not within 0.99 of an earlier one: "
      + ", ".join(labels[j] for j in keep[:20]) + (" ..." if len(keep) > 20 else ""))

# effective rank
z = (g - g.mean(0)) / np.maximum(g.std(0), 1e-8)
s = np.linalg.svd(z, compute_uv=False)
ev = s ** 2 / (s ** 2).sum()
print(f"\nsingular spectrum (z-scored): " + " ".join(f"{v:.3f}" for v in ev[:10]))
print(f"  components needed for 90 % of the variance: {int(np.searchsorted(np.cumsum(ev), 0.9) + 1)}, "
      f"for 99 %: {int(np.searchsorted(np.cumsum(ev), 0.99) + 1)}")
