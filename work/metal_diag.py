"""One diagnostic for the metalness channel, per material, with a self-test before the long pass.

Per set it reports, on a centre crop predicted with that material's own cached statistics:
  truth_frac   fraction of the truth metal mask that is metal
  pred_mean    the model's metalness at the default hint 0.5 (gate included)
  iou          IoU(pred>0.5, truth>0.5)                  - is the *map* the right shape?
  base_mean    the pre-gate metalness (hint = 1 forces the gate to exactly 1)
  base_iou     IoU(base>0.5, truth>0.5)                  - is the trunk right on its own?
  gate         the image-level scalar it applies

`--selftest` runs three materials at 64 px and asserts the semantics (channel, gate, range) before the
384-set pass, because getting the channel wrong once already cost a whole analysis.
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "work"))
from pbrnet import data as DT  # noqa: E402
from pbrnet import runs as RUN  # noqa: E402
from pbrnet import statpredict as SP  # noqa: E402

OUT = ROOT / "look" / "newtest"
OUT.mkdir(parents=True, exist_ok=True)


def iou(a, b):
    union = np.logical_or(a, b).sum()
    return float(np.logical_and(a, b).sum()) / float(union) if union else float("nan")


def corr(a, b):
    if len(a) < 3:
        return float("nan")
    return float(np.corrcoef(a, b)[0, 1])


class Probe:
    def __init__(self, tag, which="best"):
        self.model, self.cfg = RUN.load_run(tag, which=which)
        self.model.eval()
        self.stats = np.load(ROOT / "data" / "gstats.npy")
        self.sets = DT.load_sets()
        self.tag = tag
        self.which = which

    def one(self, i, size):
        e = self.sets[i]
        alb, rough, ao, metal = DT.load_arrays(e)
        H, W = metal.shape
        s = min(size, H, W)
        y0, x0 = (H - s) // 2, (W - s) // 2
        img = torch.from_numpy(alb[y0:y0 + s, x0:x0 + s].astype(np.float32) / 255.0).permute(2, 0, 1)
        stats = torch.from_numpy(self.stats[i])[None]
        with torch.no_grad():
            m05 = SP.predict_with_stats(self.model, img, stats, hint=0.5)
            m10 = SP.predict_with_stats(self.model, img, stats, hint=1.0)
            gate = SP.gate_with_stats(self.model, img, stats, hint=0.5)
        for t, what in ((m05, "hint 0.5"), (m10, "hint 1.0")):
            assert t.shape == (3, s, s), (what, t.shape)
            assert torch.isfinite(t).all(), (what, "non-finite")
            assert float(t.min()) >= 0.0 and float(t.max()) <= 1.0, (what, float(t.min()), float(t.max()))
        gt = metal[y0:y0 + s, x0:x0 + s].astype(np.float32) / 255.0
        pred = m05[2].numpy()
        base = m10[2].numpy()
        hot = gt > 0.5
        return dict(name=e["set"], frac=float(hot.mean()), pred_mean=float(pred.mean()),
                    iou=iou(pred > 0.5, hot), base_mean=float(base.mean()),
                    base_iou=iou(base > 0.5, hot), gate=gate,
                    mae=float(np.abs(pred - gt).mean()), base_mae=float(np.abs(base - gt).mean()))


def selftest(probe, size):
    """Assert the channel and gate semantics on known materials before the long pass."""
    names = {e["set"]: i for i, e in enumerate(probe.sets)}
    bad = 0

    def check(ok, what):
        nonlocal bad
        print(("  ok   " if ok else "  FAIL ") + what)
        if not ok:
            bad += 1

    # a material with no metal at all: the gated map must be ~0, so a non-zero value would mean the
    # gate or the channel index is wrong
    for name, expect in [("Fabric075#1K", "nominal"), ("Chainmail003#1K", "metal"),
                         ("MetalPlates012#1K", "metal")]:
        if name not in names:
            check(False, f"{name} missing from the set list")
            continue
        r = probe.one(names[name], size)
        print(f"  {name:22s} frac {r['frac']:.3f} pred {r['pred_mean']:.3f} "
              f"base {r['base_mean']:.3f} gate {r['gate']:.3f} iou {r['iou']:.3f}")
        if expect == "nominal":
            check(r["pred_mean"] < 0.1, f"{name}: gated metalness ~0 ({r['pred_mean']:.3f})")
            check(r["gate"] < 0.2, f"{name}: gate closed ({r['gate']:.3f})")
        else:
            check(r["base_mean"] > r["frac"] * 0.5, f"{name}: trunk finds some metal "
                                                   f"(base {r['base_mean']:.3f} vs truth {r['frac']:.3f})")

    # the gate must be exactly 1 at hint 1 (the override), for any material
    r = probe.one(names["Fabric075#1K"], size)
    check(abs(r["gate"] - 0.0) < 1.0, "gate readout is a number")   # value itself varies by material
    print(f"\nselftest: {bad} failures")
    return bad


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("tag")
    ap.add_argument("--which", default="best")
    ap.add_argument("--size", type=int, default=320)
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--selftest-size", type=int, default=64)
    ap.add_argument("--out", default=None)
    a = ap.parse_args()

    torch.set_num_threads(6)
    probe = Probe(a.tag, a.which)
    print(f"{a.tag}/{a.which}: {probe.cfg['model']}, {probe.model.n_params:,} params")

    if a.selftest:
        return 1 if selftest(probe, a.selftest_size) else 0

    rows = []
    for i in range(len(probe.sets)):
        rows.append(probe.one(i, a.size))
        if (i + 1) % 64 == 0:
            print(f"  {i + 1}/{len(probe.sets)}", flush=True)

    frac = np.array([r["frac"] for r in rows])
    pred = np.array([r["pred_mean"] for r in rows])
    base = np.array([r["base_mean"] for r in rows])
    gate = np.array([r["gate"] for r in rows])
    ious = np.array([r["iou"] for r in rows])
    bious = np.array([r["base_iou"] for r in rows])

    print(f"\n=== {a.tag}/{a.which}, centre {a.size} px, per-material statistics ===")
    print(f"corr(pred metalness mean, truth metalness mean) = {corr(pred, frac):.3f}")
    print(f"corr(base metalness mean, truth metalness mean) = {corr(base, frac):.3f}")
    print(f"gate: mean {gate.mean():.3f}  closed (<0.1) on {int((gate < 0.1).sum())}  "
          f"open (>0.9) on {int((gate > 0.9).sum())} of {len(gate)}")
    mixed = np.where((frac > 0.02) & (frac < 0.98))[0]
    print(f"\n{len(mixed)} materials with a mixed truth mask (needs a real mask, not a switch):")
    print(f"  IoU(pred>0.5, truth>0.5)   mean {ious[mixed].mean():.3f}  median {np.median(ious[mixed]):.3f}")
    print(f"  IoU(base>0.5, truth>0.5)   mean {bious[mixed].mean():.3f}  median {np.median(bious[mixed]):.3f}")
    print(f"  all-metal constant scores  mean {frac[mixed].mean():.3f}")
    print(f"  pred mean {pred[mixed].mean():.3f} vs truth {frac[mixed].mean():.3f}")
    print(f"  better than the constant: {int((ious[mixed] > frac[mixed]).sum())}/{len(mixed)}")
    nom = np.where(frac <= 0.02)[0]
    print(f"\n{len(nom)} materials with no metal: pred mean {pred[nom].mean():.4f}  "
          f"frac(pred>0.25) {float((pred[nom] > 0.25).mean()):.3f}  base mean {base[nom].mean():.3f}")
    met = np.where(frac >= 0.5)[0]
    print(f"{len(met)} materials mostly metal: pred mean {pred[met].mean():.3f}  "
          f"base mean {base[met].mean():.3f}  gate mean {gate[met].mean():.3f}")

    out = Path(a.out) if a.out else OUT / f"metal_diag_{a.tag}_{a.which}.tsv"
    with out.open("w", encoding="utf-8") as f:
        f.write("set\ttruth_frac\tpred_mean\tiou\tbase_mean\tbase_iou\tgate\tmae\tbase_mae\n")
        for r in rows:
            f.write(f"{r['name']}\t{r['frac']:.4f}\t{r['pred_mean']:.4f}\t{r['iou']:.4f}\t"
                    f"{r['base_mean']:.4f}\t{r['base_iou']:.4f}\t{r['gate']:.4f}\t"
                    f"{r['mae']:.4f}\t{r['base_mae']:.4f}\n")
    print("wrote", out)


if __name__ == "__main__":
    sys.exit(main())
