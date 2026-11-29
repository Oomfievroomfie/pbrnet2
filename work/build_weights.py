"""Mix-aware set sampling: emphasise the textures whose metalness map actually varies.

282 of 384 sets have an all-zero metalness map, and most of the rest are all-one.  A per-pixel
metalness decision only exists in the sets with a *mixed* map (object/atlas sheets, metal plates
with rust).  Uniform sampling puts ~2-4 % of the training budget on those pixels, so the model
learns texture-level rules and never learns the within-image decision -- which is exactly what the
rendered failures show (a brass atlas called non-metal while its black backing is called metal).

Sampling weight for a set:  w = 1 + alpha * 4 p (1 - p),  p = mean metalness of the set.
All-zero and all-one sets get w = 1 (unchanged); mixed sets get up to 1 + alpha.
"""
import json
from pathlib import Path

import numpy as np

from pbrnet import data as DT

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "data" / "set_weight.json"


def main():
    sets = DT.load_sets()
    w = {}
    info = []
    for e in sets:
        _, _, _, metal = DT.load_arrays(e)
        p = float(metal.astype(np.float32).mean() / 255.0)
        mix = 4.0 * p * (1.0 - p)
        w[e["set"]] = 1.0 + 3.0 * mix
        info.append((e["set"], round(p, 3), round(mix, 3), round(w[e["set"]], 3)))
    OUT.write_text(json.dumps(w, indent=0))
    info.sort(key=lambda x: -x[1] * (1 - x[1]))
    print(f"{len(w)} sets, weight range {min(w.values()):.2f} .. {max(w.values()):.2f}")
    print("most-mixed sets:")
    for row in info[:12]:
        print("   ", row)
    print("fraction of sets with weight > 1.5:", sum(1 for v in w.values() if v > 1.5))
    print("wrote", OUT)


if __name__ == "__main__":
    main()
