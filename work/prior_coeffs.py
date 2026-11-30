import sys

import numpy as np

sys.path.insert(0, ".")
from pbrnet import data as DT

ck = np.load("../data/prior_ridge.npz")
names = ["luma", "saturation", "fine_energy", "coarse_luma", "channel_spread", "chroma_ratio"]
print("cv ratio", float(ck["cv_ratio"]))
print("standardised coefficients (per 1 sd of the feature):")
for n, w in zip(names, ck["w"][:-1]):
    print(f"  {n:15s} {w:+.4f}")
print(f"  {'intercept':15s} {ck['w'][-1]:+.4f}")
print("feature means", ck["mu"].round(4).tolist())
print("feature sds  ", ck["sd"].round(4).tolist())

O = np.load("../data/out_stats.npy")
print("\nwhat is being predicted (out_stats columns):")
labels = ["roughness", "AO", "metalness"]
for c, lab in enumerate(labels):
    print(f"  {lab:10s} mean {O[:, 3 * c]:.3f}  std {O[:, 3 * c + 1]:.3f}  mad {O[:, 3 * c + 2]:.3f}  "
          f"(means over 384 materials)")
print("\nthe prior predicts out_stats[:, 6] only: the metalness MEAN per material")
print("  range", round(float(O[:, 6].min()), 3), "to", round(float(O[:, 6].max()), 3),
      " mean", round(float(O[:, 6].mean()), 3))
print("  correlation with the metalness STD (col 7):", round(float(np.corrcoef(O[:, 6], O[:, 7])[0, 1]), 3))
print("  correlation with the roughness mean (col 0):", round(float(np.corrcoef(O[:, 6], O[:, 0])[0, 1]), 3))
print("  correlation with the AO mean (col 3):", round(float(np.corrcoef(O[:, 6], O[:, 3])[0, 1]), 3))
