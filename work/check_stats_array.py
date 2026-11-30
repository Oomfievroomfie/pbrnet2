"""Is out_stats[:,3] (AO mean) really ~identical to out_stats[:,6] (metalness mean)?"""
import sys

import numpy as np

sys.path.insert(0, ".")
from pbrnet import data as DT

O = np.load("../data/out_stats.npy")
ao, met = O[:, 3], O[:, 6]
print("AO mean   first 10:", np.round(ao[:10], 4).tolist())
print("metal mean first 10:", np.round(met[:10], 4).tolist())
print("max |AO mean - metal mean| =", round(float(np.abs(ao - met).max()), 6))
print("exactly equal:", int((ao == met).sum()), "of", len(ao))

# check against the actual target arrays for a few sets
sets = DT.load_sets()
print("\nrecomputed from the image arrays:")
for i in (0, 1, 2, 50, 200):
    alb, rough, ao_u8, met_u8 = DT.load_arrays(sets[i])
    print(f"  {sets[i]['set'][:34]:34s} AO {ao_u8.astype(np.float32).mean() / 255:.4f} "
          f"(stats {O[i, 3]:.4f})   metal {met_u8.astype(np.float32).mean() / 255:.4f} "
          f"(stats {O[i, 6]:.4f})")
