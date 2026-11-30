"""Calibrate the gate's decision threshold: level = sigmoid((z - b) / T), b fitted on dev, judged on hold.

The gate's target was `metalness mean > 0.01`, so the boundary its sigmoid learned is an artefact of an
arbitrary label, not of the error. Moving that boundary is a single scalar, needs no retraining, and is
measured here on splits that were not used to pick it:

  fit b and T on the dev spec (786 432 px, different samples from hold),
  report the hold spec at that (b, T) plus the external folder.

Usage: python work/gate_calibrate.py [tag] [which]
"""
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "work"))
from build_stats import stats_from_image  # noqa: E402
from pbrnet import data as DT  # noqa: E402
from pbrnet import evaluate as EV  # noqa: E402
from pbrnet import infer as INF  # noqa: E402
from pbrnet import runs as RUN  # noqa: E402
from gate_soften import base_map, base_of, gate_logit, to_rgb  # noqa: E402

TAG = sys.argv[1] if len(sys.argv) > 1 else "r43_ship"
WHICH = sys.argv[2] if len(sys.argv) > 2 else "best"
EXT = ROOT / "copyrighted_nocommit"
NAMED = ["Tx_ex_stronghold_wall01.png", "Tx_BM_rock_snow_01a.png", "TX_B_N_Nord_M_H02.BMP"]
BS = np.round(np.arange(-1.0, 3.01, 0.25), 2)
TS = [1.0, 1.5, 2.0]


def collect(model, spec, splits):
    pts = EV.points_for(spec, splits)
    tgt = np.concatenate([p["tgt"] for p in pts], 0)
    lat = EV._descriptors(pts, "circular", True, model.needs_colour, False, hint=0.5)
    lat = EV.with_stats_head(model, lat, pts)
    bases, zs = [], []
    with torch.no_grad():
        for s in range(0, len(lat), 8192):
            x = torch.from_numpy(np.asarray(lat[s : s + 8192], dtype=np.float32))
            bases.append(base_of(model, x).numpy())
            zs.append(gate_logit(model, x).numpy())
    return np.concatenate(bases, 0), np.concatenate(zs, 0), tgt


def mse_at(base, z, tgt, b, T):
    lvl = 1.0 / (1.0 + np.exp(-(z - b) / T))
    return float(np.mean((np.clip(base[:, 2] * lvl, 0, 1) - tgt[:, 2]) ** 2))


def main():
    torch.set_num_threads(6)
    model, cfg = RUN.load_run(TAG, which=WHICH)
    model.eval()
    print(f"{TAG}/{WHICH}: {cfg['model']}, {model.n_params:,} params")
    splits = DT.make_splits()
    base_d, z_d, tgt_d = collect(model, "dev", splits)
    base_h, z_h, tgt_h = collect(model, "hold", splits)
    print(f"dev {len(tgt_d)} px, hold {len(tgt_h)} px")

    print(f"\n{'b':>5s} {'T':>4s} {'dev metal MSE':>14s} {'hold metal MSE':>15s}")
    best = None
    for T in TS:
        for b in BS:
            d = mse_at(base_d, z_d, tgt_d, b, T)
            if best is None or d < best[0]:
                best = (d, b, T)
            if abs(b * 4 - round(b * 4)) < 1e-9 and (b * 4) % 2 == 0:
                print(f"{b:5.2f} {T:4.1f} {d:14.5f} {mse_at(base_h, z_h, tgt_h, b, T):15.5f}")
    d, b, T = best
    h = mse_at(base_h, z_h, tgt_h, b, T)
    print(f"\nfitted on dev: b = {b:+.2f}, T = {T:.2f}  -> dev MSE {d:.5f}, hold MSE {h:.5f}")
    print(f"the shipped gate is b = 0, T = 1: hold MSE {mse_at(base_h, z_h, tgt_h, 0, 1):.5f}")

    # external folder at the fitted (b, T) and at the shipped setting
    ext = []
    for folder in ["test_nometal", "test_yesmetal"]:
        for p in sorted((EXT / folder).iterdir()):
            if "_XX_metalhint" in p.name or not p.is_file():
                continue
            im = to_rgb(Image.open(p))
            a = np.asarray(im, dtype=np.float32)[None].transpose(0, 3, 1, 2) / 255.0
            g54 = stats_from_image(torch.from_numpy(a)).numpy().reshape(-1)
            xg = torch.zeros(1, 753)
            xg[0, 0] = 0.5
            xg[0, 699:753] = torch.from_numpy(g54)
            zi = float(gate_logit(model, xg)[0])
            x = torch.from_numpy(np.asarray(im, dtype=np.uint8).astype(np.float32) / 255.0).permute(2, 0, 1)
            ext.append(dict(name=p.name, folder=folder, base=base_map(model, x, 0.5), z=zi))

    def agg(b, T):
        f = lambda zi: 1.0 / (1.0 + np.exp(-(zi - b) / T))
        nm = np.mean([np.clip(e["base"] * f(e["z"]), 0, 1).mean()
                      for e in ext if e["folder"] == "test_nometal"])
        ym = np.mean([np.clip(e["base"] * f(e["z"]), 0, 1).mean()
                      for e in ext if e["folder"] == "test_yesmetal"])
        named = {e["name"]: np.clip(e["base"] * f(e["z"]), 0, 1).mean()
                 for e in ext if e["name"] in NAMED}
        return nm, ym, named

    print(f"\n{'setting':22s} {'ext no-metal':>13s} {'ext yes-metal':>14s} {'stronghold':>11s} "
          f"{'rock_snow':>10s} {'nord':>6s}")
    for label, bb, TT in [("shipped (b=0, T=1)", 0.0, 1.0), (f"fitted (b={b:+.2f}, T={T:.1f})", b, T)]:
        nm, ym, named = agg(bb, TT)
        print(f"{label:22s} {nm:13.3f} {ym:14.3f} {named[NAMED[0]]:11.3f} "
              f"{named[NAMED[1]]:10.3f} {named[NAMED[2]]:6.3f}")


if __name__ == "__main__":
    main()
