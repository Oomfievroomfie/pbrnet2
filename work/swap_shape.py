"""Does the fingerprint swap change the *shape* of the map or only its level?

`work/ab_probe.py` shows the AO background level of AM_BP1 follows the fingerprint it is given, not the
pixels. That is consistent with two very different mechanisms:

  a level lookup      - the map's structure comes from the pixels, and the fingerprint scales/offsets it
  a content lookup    - the fingerprint selects a different map altogether

Per-pixel comparison of the two predictions settles which: correlation near 1 with a non-zero offset and
a small residual means the structure is the same to within the level change.
"""
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "work"))
import memo_diag as MD  # noqa: E402
from pbrnet import data as DT  # noqa: E402
from pbrnet import runs as RUN  # noqa: E402
from pbrnet import statpredict as SP  # noqa: E402

TAGS = sys.argv[1:] or ["r52_cat"]


def main():
    sets = {e["set"]: e for e in DT.load_sets()}
    for tag in TAGS:
        model, cfg = RUN.load_run(tag)
        print(f"{tag}: exact={int(bool(cfg.get('exact_photo')))} seed={cfg.get('seed')}")
        for name in MD.PAIR:
            alb, *_ = DT.load_arrays(sets[name])
            img = MD.as_img(alb)
            m = MD.bgmask(alb)
            outs = {}
            for st_name in MD.PAIR:
                alb2, *_ = DT.load_arrays(sets[st_name])
                st = MD.fp(MD.as_img(alb2))
                outs[st_name] = SP.predict_with_stats(model, img, MD.st_t(st), hint=0.5,
                                                     mode="circular", rows=128)
            own = outs[name][1].reshape(-1).numpy()
            oth = outs[MD.PAIR[0] if name == MD.PAIR[1] else MD.PAIR[1]][1].reshape(-1).numpy()
            d = own - oth
            corr = float(np.corrcoef(own, oth)[0, 1])
            print(f"  {name}: AO own vs swapped fingerprint, per pixel: corr {corr:.4f}  "
                  f"mean shift {d.mean():+.3f}  residual std {d.std():.3f}  "
                  f"|shift| / residual {abs(d.mean()) / max(d.std(), 1e-9):.2f}")
            print(f"         after removing the mean shift: max|diff| {np.abs(d - d.mean()).max():.3f}, "
                  f"background-level |diff| "
                  f"{abs(own[torch.from_numpy(m).numpy().reshape(-1)].mean() - oth[np.asarray(m).astype(bool).reshape(-1)].mean()):.3f}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
