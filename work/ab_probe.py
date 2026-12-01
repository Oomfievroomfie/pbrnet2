"""Read the A/B arms out on the two things that matter, for any checkpoint list.

1. The memorisation probe (`work/memo_diag.py` part 2): AM_BP1 and AM_BP3 are the same breastplate at two
   contrasts with different AO background darkness. Predict each with its own fingerprint and with the
   other's. If the AO background follows the *fingerprint*, the level is being read out of the per-image
   statistics, not off the pixels.
2. The frozen oracle's AO mean on each of the two fingerprints, i.e. how much of the difference between
   the two images' target statistics the oracle reproduces.

Usage: python work/ab_probe.py <tag> [<tag> ...]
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


def probe(tag):
    model, cfg = RUN.load_run(tag)
    sets = {e["set"]: e for e in DT.load_sets()}
    imgs, gts, stats, masks = {}, {}, {}, {}
    for name in MD.PAIR:
        alb, rough, ao, metal = DT.load_arrays(sets[name])
        imgs[name] = MD.as_img(alb)
        gts[name] = ao.astype(np.float32) / 255.0
        stats[name] = MD.fp(imgs[name])
        masks[name] = MD.bgmask(alb)
    mu, sd, nn, _ = MD.zspace()
    a, b = MD.PAIR
    out = {}
    for img_name in (a, b):
        for st_name, st in ((a, stats[a]), (b, stats[b])):
            y = SP.predict_with_stats(model, imgs[img_name], MD.st_t(st), hint=0.5,
                                      mode="circular", rows=128)
            out[(img_name, st_name)] = float(y[1][torch.from_numpy(masks[img_name])].mean())
    oracle_ao = {n: float(MD.oracle(model, stats[n])[0, 1]) for n in (a, b)}
    truth = {n: float(gts[n].mean()) for n in (a, b)}
    print(f"{tag:10s} {cfg.get('model','?')[:26]:26s} exact={int(bool(cfg.get('exact_photo')))} "
          f"seed={cfg.get('seed')}")
    print(f"  GT ao: {a} {truth[a]:.3f}  {b} {truth[b]:.3f}  (pair mean "
          f"{0.5 * (truth[a] + truth[b]):.3f})")
    print(f"  own fingerprint   {a} ao bg {out[(a, a)]:.3f}   {b} ao bg {out[(b, b)]:.3f}   "
          f"-> difference {out[(a, a)] - out[(b, b)]:+.3f} vs GT {truth[a] - truth[b]:+.3f}")
    print(f"  swapped           {a} ao bg {out[(a, b)]:.3f}   {b} ao bg {out[(b, a)]:.3f}   "
          f"-> the pixels barely matter if these follow the fingerprint")
    print(f"  oracle ao mean    {a} {oracle_ao[a]:.3f}   {b} {oracle_ao[b]:.3f}   "
          f"-> reproduces {100 * (oracle_ao[a] - oracle_ao[b]) / (truth[a] - truth[b]):.0f} % of the "
          f"target gap")
    print(f"  fingerprint distance of the pair {MD.zdist(stats[a], stats[b], mu, sd):.2f} z "
          f"(different materials are {nn:.2f} apart)")
    return dict(tag=tag, exact=bool(cfg.get('exact_photo')), seed=cfg.get('seed'),
                gt_a=truth[a], gt_b=truth[b],
                own_a=out[(a, a)], own_b=out[(b, b)],
                swap_a=out[(a, b)], swap_b=out[(b, a)],
                oracle_gap=oracle_ao[a] - oracle_ao[b])


def main():
    tags = sys.argv[1:]
    if not tags:
        print(__doc__)
        return 1
    rows = [probe(t) for t in tags]
    print("\nsummary")
    print(f"  {'tag':10s} {'exact':5s} {'seed':4s} {'ao bg A':>8s} {'ao bg B':>8s} "
          f"{'A-B':>7s} {'swap A':>7s} {'swap B':>7s}")
    for r in rows:
        print(f"  {r['tag']:10s} {str(r['exact']):5s} {str(r['seed']):4s} {r['own_a']:8.3f} "
              f"{r['own_b']:8.3f} {r['own_a'] - r['own_b']:+7.3f} {r['swap_a']:7.3f} {r['swap_b']:7.3f}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
