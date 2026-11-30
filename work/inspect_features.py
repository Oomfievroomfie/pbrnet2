"""What is available per material that is not the material's identity."""
import sys

import numpy as np

sys.path.insert(0, ".")
from pbrnet import data as DT

g = np.load("../data/gstats.npy")
o = np.load("../data/out_stats.npy")
print("gstats", g.shape, "out_stats", o.shape)
print("gstats col means", np.round(g.mean(0), 3)[:12], "...")
print("gstats col ranges", np.round(g.min(0), 3)[:6], "to", np.round(g.max(0), 3)[:6])
print("out_stats col means", np.round(o.mean(0), 3))
print("metalness mean/std/mad columns 6,7,8:")
print("  mean range", round(float(o[:, 6].min()), 3), round(float(o[:, 6].max()), 3))
print("  how many materials have metalness mean exactly 0:", int((o[:, 6] <= 0).sum()), "of", len(o))
print("  std range", round(float(o[:, 7].min()), 3), round(float(o[:, 7].max()), 3))
# how much of metalness prevalence is explained by a couple of physically-sensible features?
sets = DT.load_sets()
print("sets", len(sets))
