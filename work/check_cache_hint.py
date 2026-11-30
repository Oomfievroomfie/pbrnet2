"""What hint value is actually in the descriptor caches the holdout numbers were computed from?"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, ".")

from pbrnet import data as DT
from pbrnet import evaluate as EV

splits = DT.make_splits()
pts = EV.points_for("hold", splits)
for hint in (0.5, 1.0):
    key = EV._desc_key(pts, "circular", hint)
    f = EV.CACHE / f"{key}.npy"
    print(f"hint {hint}: cache file {f.name} exists {f.exists()}")
    if f.exists():
        a = np.load(f, mmap_mode="r")
        vals = np.unique(np.asarray(a[:, 0:3]))
        print(f"  rows {a.shape[0]}  unique values in the three hint slots: {vals[:5]}"
              f"{' ...' if len(vals) > 5 else ''}  count {len(vals)}")

# and confirm what the default evaluation path uses
print("evaluate default hint:", EV.evaluate.__defaults__)
print("_descriptors default hint:", EV._descriptors.__defaults__)
