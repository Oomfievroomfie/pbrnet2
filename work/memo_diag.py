"""Is the network memorising per-image levels, and do the extra heads see the same augmented sample?

Two questions, one script.

1. CONSISTENCY AUDIT.  The model consumes five things (8.19): the 672-number descriptor, the 27 chroma
   features, the 48 local-operator numbers, the hint slots, the 54 whole-image statistics, and the 9
   numbers `head9` derives from those 54 (the frozen statistics oracle, 8.10/8.16).  Every one of them
   must describe the *same* augmented sample, or the training pair cannot occur at inference.  The
   trainer claims to match scale, tint, gain and the AO-baked albedo; this measures, per augmentation,
   the fingerprint the trainer passes against the fingerprint the augmented image actually has.

2. PER-IMAGE MEMORISATION.  AM_BP1 and AM_BP3 are the same breastplate rendered twice, differing by
   contrast, with different AO background darkness in the targets.  If the model reproduces both
   backgrounds, something in its input identifies the image; the candidate is the 54-number fingerprint,
   which is a per-material ID by construction, and `head9`, which maps it to that material's own output
   statistics.  The test is a fingerprint swap: pixels of one image, fingerprint of the other.  If the
   prediction follows the fingerprint, the level came from the fingerprint and not from the pixels.

Run `--selftest` first (asserts channel layout, statistics source, background mask, value ranges).
"""
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "work"))
from build_stats import stats_from_image  # noqa: E402
from pbrnet import data as DT  # noqa: E402
from pbrnet import runs as RUN  # noqa: E402
from pbrnet import statpredict as SP  # noqa: E402

TAG = "r52_cat"
PAIR = ("AM_BP1", "AM_BP3")
TINT = (1.2, 0.8, 1.2)
GAINS = (0.55, 1.5)
GAMMAS = (0.7, 1.45)


# ----------------------------------------------------------------------------- helpers
def as_img(alb_u8, tint=(1.0, 1.0, 1.0), gain=1.0, gamma=1.0):
    """uint8 albedo -> [3,h,w] float in [0,1] with the same clip points the trainer uses."""
    a = alb_u8.astype(np.float32) / 255.0
    a = np.clip(a * np.asarray(tint, dtype=np.float32), 0.0, 1.0)
    a = np.clip(a * gain, 0.0, 1.0)
    a = np.clip(a ** gamma, 0.0, 1.0)
    return torch.from_numpy(np.ascontiguousarray(a)).permute(2, 0, 1)


def fp(img):
    """The 54 whole-image statistics of an image, the way inference computes them."""
    return stats_from_image(img[None]).numpy().reshape(1, 54)


def zspace():
    g = np.load(ROOT / "data" / "gstats.npy")
    mu, sd = g.mean(0), np.maximum(g.std(0), 1e-6)
    z = (g - mu) / sd
    d = np.sqrt(((z[:, None, :] - z[None, :, :]) ** 2).mean(-1))
    np.fill_diagonal(d, np.inf)
    return mu, sd, float(np.median(d.min(1))), float(np.median(d[d < np.inf]))


def zdist(a, b, mu, sd):
    return float(np.sqrt((((a - b) / sd) ** 2).mean()))


def bgmask(alb_u8, thr=0.05):
    """Background of these object renders: the near-black surround of the albedo."""
    luma = (alb_u8.astype(np.float32) / 255.0) @ np.array([0.299, 0.587, 0.114], np.float32)
    return luma < thr


def st_t(x):
    """numpy statistics -> the 2-D float tensor the inference helpers expect."""
    return torch.as_tensor(np.atleast_2d(np.asarray(x, dtype=np.float32)))


def oracle(model, g):
    """The frozen statistics oracle's nine numbers: [r,ao,m] means, stds, then MADs. Shape (n, 9)."""
    with torch.no_grad():
        return model.head9(torch.as_tensor(np.atleast_2d(g), dtype=torch.float32)).numpy()


# ----------------------------------------------------------------------------- selftest
def selftest():
    sets = {e["set"]: e for e in DT.load_sets()}
    print(f"  {len(sets)} sets in the catalogue")
    for name in PAIR:
        check(name in sets, f"{name} is in the catalogue")
    e = sets[PAIR[0]]
    alb, rough, ao, metal = DT.load_arrays(e)
    print(f"  {PAIR[0]}: albedo {alb.shape}, ao {ao.shape}, dtypes {alb.dtype}/{ao.dtype}")
    check(alb.dtype == np.uint8 and ao.dtype == np.uint8, "arrays are uint8")
    check(ao.ndim == 2, "AO is one channel")

    # the statistics must be the per-octave [mean rgb, std rgb] layout, 9 levels x 6
    img = as_img(alb)
    s = fp(img)
    check(s.shape == (1, 54), f"fingerprint is 54 wide, got {s.shape}")
    check(float(s.min()) >= 0.0 and float(s.max()) <= 1.0, "fingerprint in [0,1] for a [0,1] image")
    # feature j has channel j % 3 (build_stats layout); level j//6
    img2 = as_img(alb, tint=TINT)
    s2 = fp(img2)
    ch = np.arange(54) % 3
    t = np.asarray(TINT, np.float32)[ch]
    err = float(np.abs(s2 - np.clip(s * t, 0, 1)).max())
    check(err < 2e-3, f"tint on the fingerprint is analytic (max err {err:.1e})")

    # the background mask has to be the surround, not the object
    m = bgmask(alb)
    frac = float(m.mean())
    check(0.02 < frac < 0.60, f"background mask covers {frac * 100:.1f} % of the image")
    luma = (alb.astype(np.float32) / 255.0) @ np.array([0.299, 0.587, 0.114], np.float32)
    check(float(luma[m].mean()) < 0.05 < float(luma[~m].mean()),
          "background is darker than the object in the albedo")

    # the model + oracle path
    model, _ = RUN.load_run(TAG)
    s9 = oracle(model, s)[0]
    check(s9.shape == (9,), f"oracle returns nine numbers, got {s9.shape}")
    check(np.all(np.isfinite(s9)), "oracle output is finite")
    check(abs(float(s9[1]) - float(ao.mean()) / 255.0) < 0.15,
          f"oracle AO mean {s9[1]:.3f} is near the target AO mean {ao.mean() / 255.0:.3f}")
    out = SP.predict_with_stats(model, img, st_t(s), hint=0.5, mode="circular", rows=128)
    check(tuple(out.shape) == (3,) + alb.shape[:2], f"prediction shape {tuple(out.shape)}")
    check(float(out.min()) >= 0.0 and float(out.max()) <= 1.0 and torch.isfinite(out).all(),
          "prediction in [0,1] and finite")
    print("  SELFTEST PASS")


def check(cond, msg):
    print(f"  [{'ok' if cond else 'FAIL'}] {msg}")
    if not cond:
        raise SystemExit(f"selftest failed: {msg}")


# ----------------------------------------------------------------------------- part 1
def audit():
    print("\n== consistency audit: does every head see the same augmented sample ==")
    mu, sd, nn, med = zspace()
    print(f"  training cloud, per-feature z units: median nearest-neighbour distance between two "
          f"different materials {nn:.2f}, median of all pairs {med:.2f}")

    sets = DT.load_sets()[:24]
    rows = []
    for e in sets:
        alb, rough, ao, metal = DT.load_arrays(e)
        base = fp(as_img(alb)).reshape(-1)
        line = {}
        for name, kw in (("tint", dict(tint=TINT)),
                         ("tint<=1", dict(tint=(1.0, 0.8, 1.0))),
                         ("gain 1.5", dict(gain=1.5)),
                         ("gain 0.55", dict(gain=0.55)),
                         ("gamma 0.7", dict(gamma=0.7)),
                         ("gamma 1.45", dict(gamma=1.45))):
            truth = fp(as_img(alb, **kw)).reshape(-1)
            ch = np.arange(54) % 3
            passed = base.copy()
            if name == "tint":
                passed = np.clip(passed * np.asarray(TINT, np.float32)[ch], 0, 1)
            elif name == "tint<=1":
                passed = passed * np.asarray((1.0, 0.8, 1.0), np.float32)[ch]
            elif name.startswith("gain"):
                passed = np.clip(passed * float(name.split()[1]), 0, 1)
            elif name.startswith("gamma"):
                passed = passed.copy()          # nothing applied - this is the suspicion
            line[name] = (zdist(truth, passed, mu, sd), zdist(truth, base, mu, sd))
        rows.append(line)
        print(f"  {e['set'][:26]:26s} " + "  ".join(
            f"{n}: pair-vs-sample {v[0]:.2f} (sample-vs-unaug {v[1]:.2f})" for n, v in line.items()))

    print("\n  median, in z units: distance between the fingerprint the trainer PAIRS with an augmented")
    print("  sample and the fingerprint that sample actually has (and, for reference, how far the")
    print("  sample moved from the unaugmented image at all):")
    for name in rows[0]:
        a = float(np.median([r[name][0] for r in rows]))
        b = float(np.median([r[name][1] for r in rows]))
        ok = a < 0.02 and b > 0.05          # matched by construction, and the op does something
        print(f"    {name:12s} pair-vs-sample {a:5.2f}   sample-vs-unaugmented {b:5.2f}   "
              f"{'EXACT' if ok else '** MISMATCH **'}")
    print(f"    (a distance of {nn:.2f} separates two *different* materials)")
    print("  The per-sample photometric jitter is drawn from these ranges; the rows marked EXACT are the")
    print("  ones `--exact_photo` keeps (tint <= 1, gain <= 1, no gamma), the rest are what the shipped")
    print("  recipe still draws. A saturation (factor > 1) and any gamma are not expressible on the")
    print("  fingerprint, whose transform is linear.")


# ----------------------------------------------------------------------------- part 2
def memorisation():
    print("\n== per-image memorisation: AM_BP1 vs AM_BP3 ==")
    model, _ = RUN.load_run(TAG)
    sets = {e["set"]: e for e in DT.load_sets()}
    imgs, gts, stats = {}, {}, {}
    for name in PAIR:
        alb, rough, ao, metal = DT.load_arrays(sets[name])
        img = as_img(alb)
        imgs[name] = img
        gts[name] = (rough, ao, metal)
        stats[name] = fp(img)
        m = bgmask(alb)
        luma = (alb.astype(np.float32) / 255.0) @ np.array([0.299, 0.587, 0.114], np.float32)
        print(f"  {name}: {alb.shape[1]}x{alb.shape[0]}  background {m.mean() * 100:.1f} %  "
              f"albedo luma bg {luma[m].mean():.3f} object {luma[~m].mean():.3f}   "
              f"GT ao bg {ao[m].mean() / 255.0:.3f} object {ao[~m].mean() / 255.0:.3f}   "
              f"GT rough bg {rough[m].mean() / 255.0:.3f}")

    mu, sd, nn, med = zspace()
    d = zdist(stats[PAIR[0]], stats[PAIR[1]], mu, sd)
    print(f"  fingerprint distance between the pair: {d:.2f} z units "
          f"(two *different* materials are {nn:.2f} apart)")
    mean_stats = 0.5 * (stats[PAIR[0]] + stats[PAIR[1]])

    print("\n  prediction with each image's own fingerprint, and with the other's:")
    results = {}
    for img_name, st_name, st in (
        (PAIR[0], PAIR[0], stats[PAIR[0]]),
        (PAIR[0], PAIR[1], stats[PAIR[1]]),
        (PAIR[0], "mean", mean_stats),
        (PAIR[1], PAIR[1], stats[PAIR[1]]),
        (PAIR[1], PAIR[0], stats[PAIR[0]]),
        (PAIR[1], "mean", mean_stats),
    ):
        out = SP.predict_with_stats(model, imgs[img_name], st_t(st), hint=0.5, mode="circular",
                                    rows=128)
        alb = gts[img_name][1]  # ao, only used for the mask below
        m = bgmask(DT.load_arrays(sets[img_name])[0])
        gate = SP.gate_with_stats(model, imgs[img_name], st_t(st), hint=0.5, mode="circular")
        results[(img_name, st_name)] = (float(out[1][torch.from_numpy(m)].mean()),
                                        float(out[1].mean()), float(out[2].mean()), gate)
        ao = gts[img_name][1]
        print(f"    pixels {img_name} + fingerprint {st_name:9s}: ao bg {results[(img_name, st_name)][0]:.3f} "
              f"(GT {ao[m].mean() / 255.0:.3f})  ao mean {results[(img_name, st_name)][1]:.3f} "
              f"metal mean {results[(img_name, st_name)][2]:.3f}  gate {gate:.3f}")

    print("\n  the frozen statistics oracle (head9) on the same fingerprints: predicted AO mean/std")
    print("  against the image's true AO mean/std:")
    for name in PAIR:
        s9 = oracle(model, stats[name])[0]
        ao = gts[name][1].astype(np.float32) / 255.0
        print(f"    {name}: oracle ao mean {s9[1]:.3f} std {s9[4]:.3f}   "
              f"truth ao mean {ao.mean():.3f} std {ao.std():.3f}")
    s9m = oracle(model, mean_stats)[0]
    print(f"    mean fingerprint: oracle ao mean {s9m[1]:.3f} std {s9m[4]:.3f}")

    print("\n  relative error of the oracle's AO mean on these two images, against the pair mean:")
    t1 = float((gts[PAIR[0]][1].astype(np.float32) / 255.0).mean())
    t2 = float((gts[PAIR[1]][1].astype(np.float32) / 255.0).mean())
    o1 = float(oracle(model, stats[PAIR[0]])[0, 1])
    o2 = float(oracle(model, stats[PAIR[1]])[0, 1])
    print(f"    truth: {t1:.3f} / {t2:.3f} (pair mean {0.5 * (t1 + t2):.3f})")
    print(f"    oracle: {o1:.3f} / {o2:.3f}   -> reproduces the difference "
          f"{(o1 - o2) / max(t1 - t2, 1e-9) * 100:.0f} % of it")
    print(f"    network: {results[(PAIR[0], PAIR[0])][0]:.3f} / {results[(PAIR[1], PAIR[1])][0]:.3f} "
          f"at hint 0.5, background of the AO map")


def main():
    if "--selftest" in sys.argv:
        selftest()
        return
    audit()
    memorisation()


if __name__ == "__main__":
    main()
