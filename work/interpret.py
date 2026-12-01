"""Is the network memorising materials, generalising, or neither? Inference-only probes.

The reporting splits cannot answer this: `make_splits` puts all 384 sets in every split and only varies
which *pixels* are sampled, so the holdout number is within-material by construction. Every probe here is
therefore a mechanism probe on an existing checkpoint - nothing is retrained.

  1. level / structure decomposition. Per material and per channel, split holdout MSE into
     (mean prediction - mean target)^2   ("level": what a per-material lookup table gets)
     and the remainder                    ("structure": within-material pattern).
     A per-material lookup ceiling is also computed: the best score any predictor that only knows the
     material's mean could achieve, fitted on the *dev* pixel sample and applied to the hold sample.
  2. identity reliance. Replace the 54 whole-image statistics block (the material fingerprint) with another
     material's, holding every pixel of the image fixed, and measure how much the metalness output moves.
  3. image reliance. Replace the local 9x9 RGB grid (and, separately, the chroma block) with per-column
     batch medians - the medians, not zeros: `_local` runs BatchNorm, so a zero image is out of distribution
     (REPORT 8.22). The change in output says how much the answer comes from the pixels.
  4. coverage. Correlate per-material error with the distance from that material's fingerprint to the
     nearest *other* material, and with the material's own target variance.

Usage: python work/interpret.py r51_1b [r48_long ...]
"""
import json
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "work"))
from pbrnet import data as DT  # noqa: E402
from pbrnet import evaluate as EV  # noqa: E402
from pbrnet import models as M  # noqa: E402

CH = ("roughness", "AO", "metalness")
SPEC = "hold"


def spans_for(pts):
    """[(set_name, (a, b))] in the point order `evaluate` uses."""
    out, i = [], 0
    for p in pts:
        k = len(p["tgt"])
        out.append((p["entry"]["set"], (i, i + k)))
        i += k
    return out


def load(tag):
    model = M.build("descrconvgate_stat9hint2st2")
    model.load_state_dict(torch.load(ROOT / "runs" / tag / "best.pt", map_location="cpu",
                                     weights_only=True))
    model.eval()
    return model


def predict(model, desc):
    outs = []
    with torch.no_grad():
        for s in range(0, len(desc), 8192):
            x = torch.from_numpy(np.asarray(desc[s:s + 8192], dtype=np.float32))
            outs.append(model.predict(x).numpy())
    return np.clip(np.concatenate(outs, 0), 0.0, 1.0)


def main():
    tags = sys.argv[1:] or ["r51_1b"]
    splits = DT.make_splits()
    pts = EV.points_for(SPEC, splits)
    spans = spans_for(pts)
    tgt = np.concatenate([p["tgt"] for p in pts], 0).astype(np.float64)
    desc = np.asarray(EV._descriptors(pts, "circular", True, True, False), dtype=np.float32)
    print(f"hold points: {desc.shape}, {len(spans)} materials")

    # the fingerprint table, and each material's distance to its nearest neighbour in it
    setstats = EV._setstats("circular")
    names = [n for n, _ in spans]
    RAW = np.stack([setstats[n] for n in names]).astype(np.float64)
    Z = (RAW - RAW.mean(0)) / (RAW.std(0) + 1e-9)
    d2 = ((Z[:, None, :] - Z[None, :, :]) ** 2).sum(-1)
    np.fill_diagonal(d2, np.inf)
    nearest = np.sqrt(d2.min(1))

    # per-material target statistics on the dev sample: a lookup fitted on *seen* pixels
    dpts = EV.points_for("dev", splits)
    dtgt = {n: [] for n in names}
    for p in dpts:
        dtgt[p["entry"]["set"]].append(p["tgt"])
    lookup = np.stack([np.concatenate(dtgt[n], 0).mean(0) for n in names]).astype(np.float64)

    report = {}
    for tag in tags:
        model = load(tag)
        pred = predict(model, desc).astype(np.float64)
        rows = []
        for k, (name, (a, b)) in enumerate(spans):
            t, p = tgt[a:b], pred[a:b]
            mt, mp = t.mean(0), p.mean(0)
            mse = ((p - t) ** 2).mean(0)
            lvl = (mp - mt) ** 2
            var_t = t.var(0)
            var_p = p.var(0)
            cov = ((p - mp) * (t - mt)).mean(0)
            look = ((lookup[k][None, :] - t) ** 2).mean(0)
            rows.append(dict(set=name, mse=mse, lvl=lvl, var_t=var_t, var_p=var_p, cov=cov,
                             lookup=look, nearest=nearest[k],
                             metal=float(t[:, 2].mean())))
        R = {key: np.stack([r[key] for r in rows]) for key in
             ("mse", "lvl", "var_t", "var_p", "cov", "lookup", "nearest", "metal")}
        # identity-lookup fraction: how much of the achievable lookup error the network reaches
        report[tag] = {key: R[key].tolist() for key in R}
        print(f"\n=== {tag}")
        print(f"{'':10s} {'MSE':>8s} {'level':>8s} {'struct':>8s} {'targetVar':>9s} "
              f"{'predVar':>8s} {'lookup':>8s} {'nghbr':>7s}")
        for c in range(3):
            mse, lvl = R["mse"][:, c].mean(), R["lvl"][:, c].mean()
            print(f"{CH[c]:10s} {mse:8.5f} {lvl:8.5f} {mse - lvl:8.5f} {R['var_t'][:, c].mean():9.5f} "
                  f"{R['var_p'][:, c].mean():8.5f} {R['lookup'][:, c].mean():8.5f} "
                  f"{R['nearest'].mean():7.3f}")
        m = R["metal"] > 0.01
        print(f"  materials with metal: {int(m.sum())}/{len(m)}; "
              f"metal MSE {R['mse'][m, 2].mean():.5f} vs non-metal {R['mse'][~m, 2].mean():.5f}")
        for c in range(3):
            print(f"  corr({CH[c]} MSE, fingerprint distance to nearest other material) = "
                  f"{np.corrcoef(R['mse'][:, c], R['nearest'])[0, 1]:+.3f}   "
                  f"corr(MSE, target variance) = {np.corrcoef(R['mse'][:, c], R['var_t'][:, c])[0, 1]:+.3f}")
        print(f"  variance ratio pred/target (metal): {R['var_p'][m, 2].mean() / max(R['var_t'][m, 2].mean(), 1e-9):.3f}")

        # ---- mechanism probes on the same pixels
        sel = np.linspace(0, len(desc) - 1, 4096).astype(np.int64)
        base = predict(model, desc[sel])
        med = np.median(desc, 0)
        probes = {}
        mat_of = np.zeros(len(desc), dtype=np.int64)
        for k, (name, (a, b)) in enumerate(spans):
            mat_of[a:b] = k
        rows = mat_of[sel]
        for label, chooser in (("fingerprint -> nearest other material", lambda k: int(np.argmin(d2[k]))),
                               ("fingerprint -> furthest material", lambda k: int(np.argmax(nearest)))):
            swapped = desc[sel].copy()
            swapped[:, 699:753] = RAW[[chooser(k) for k in rows]].astype(np.float32)
            out = predict(model, swapped)
            d = np.abs(out - base).mean(0)
            probes[label] = d.tolist()
            print(f"  {label:44s} r {d[0]:.4f}  ao {d[1]:.4f}  m {d[2]:.4f}")
        # image blocks -> per-column medians
        for label, cols in (("local 9x9 grid -> medians", slice(3, 246)),
                            ("chroma -> medians", slice(672, 699)),
                            ("all image samples -> medians", slice(3, 699))):
            z = desc[sel].copy()
            z[:, cols] = med[cols]
            out = predict(model, z)
            d = np.abs(out - base).mean(0)
            probes[label] = d.tolist()
            print(f"  {label:44s} r {d[0]:.4f}  ao {d[1]:.4f}  m {d[2]:.4f}")
        report[tag]["probes"] = probes

    out = ROOT / "runs" / "interpret.json"
    out.write_text(json.dumps({k: v for k, v in report.items()}, indent=0))
    print(f"\nwrote {out}")


if __name__ == "__main__":
    main()
