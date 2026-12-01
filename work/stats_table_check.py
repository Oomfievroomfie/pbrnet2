"""Why does `stats_from_image` of a set not equal its row in `data/gstats.npy`?

`work/dist_overlap.py --selftest` asserted they are the same function of the same image and found 7.8e-02
difference on AM_BP1. Either the stored table is stale, or it was built from something other than what
this call computes. Which one matters: the table is the whole-image input of the trunk, the frozen oracle
and the gate, so if it does not correspond to its set, every per-set number in the study is mislabelled.

Checks:
  1. per-feature difference, and which feature it is in
  2. the nearest row of the table by L2, and whether it is a different set
  3. the same comparison for the scale table (gstats_scales, scale 0 = native) and the baked table
  4. whether the table is reproducible from the *cache* arrays vs from `flat/` memmaps
"""
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "work"))
from build_stats import stats_from_image  # noqa: E402
from pbrnet import data as DT  # noqa: E402

NAMES = ("AM_BP1", "AM_BP3", "AA3_cauldron", "Planks024C#1K")


def main():
    sets = DT.load_sets()
    idx = {e["set"]: i for i, e in enumerate(sets)}
    g = np.load(ROOT / "data" / "gstats.npy")
    gs = np.load(ROOT / "data" / "gstats_scales.npy")
    print(f"gstats {g.shape}, gstats_scales {gs.shape}, sets {len(sets)}")
    for name in NAMES:
        if name not in idx:
            print(f"{name}: not in the catalogue")
            continue
        alb, *_ = DT.load_arrays(sets[idx[name]])
        img = torch.from_numpy(alb.astype(np.float32) / 255.0).permute(2, 0, 1)[None]
        s = stats_from_image(img).numpy()          # returns [54] directly, not [1, 54]
        i = idx[name]
        d = np.abs(s - g[i])
        print(f"\n{name}  image {alb.shape[1]}x{alb.shape[0]}")
        print(f"  own row:    max|diff| {d.max():.3e} at feature {int(d.argmax())} "
              f"(level {int(d.argmax()) // 6}, {'mean' if (d.argmax() % 6) < 3 else 'std'})")
        print(f"              n features over 1e-3: {int((d > 1e-3).sum())} of 54")
        dd = np.sqrt(((g - s) ** 2).mean(1))
        j = int(dd.argmin())
        print(f"  nearest row: {sets[j]['set']}  dist {dd[j]:.4f}   (own dist {dd[i]:.4f})")
        print(f"  computed[0:6] {np.round(s[:6], 4)}")
        print(f"  table   [0:6] {np.round(g[i][:6], 4)}")
        print(f"  scales table rows identical to gstats? "
              f"max|gstats_scales[i,0] - gstats[i]| {np.abs(gs[i, 0] - g[i]).max():.3e}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
