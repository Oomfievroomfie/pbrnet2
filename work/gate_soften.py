"""Soften r43's image-level gate in place - no retraining - and measure what it costs and buys.

The gate is a sigmoid on a logit z. Softening by temperature T means sigmoid(z / T): T = 1 is the trained
gate, T -> infinity is a constant 0.5, and the point of the sweep is that the "hard switch" and the
"calibrated number" I compared before are the ends of one family, not the whole space.

Everything is measured on the existing checkpoint:
  * holdout metalness MSE over the same 786 432 points the report's numbers use;
  * the external folder: the no-metal mean, the two textures that regressed, and steel;
  * the 24 metal-rich materials, where a soft gate costs the most.

Usage: python work/gate_soften.py [tag] [which]
"""
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "work"))
from pbrnet import evaluate as EV  # noqa: E402
from build_stats import stats_from_image  # noqa: E402
from pbrnet import data as DT  # noqa: E402
from pbrnet import infer as INF  # noqa: E402
from pbrnet import runs as RUN  # noqa: E402

TAG = sys.argv[1] if len(sys.argv) > 1 else "r43_ship"
WHICH = sys.argv[2] if len(sys.argv) > 2 else "best"
TEMPS = [1.0, 1.25, 1.5, 2.0, 3.0, 4.0, 8.0]
EXT = ROOT / "copyrighted_nocommit"
NAMED = ["Tx_ex_stronghold_wall01.png", "Tx_BM_rock_snow_01a.png", "TX_B_N_Nord_M_H02.BMP"]


def to_rgb(im):
    if im.mode in ("RGBA", "LA", "P"):
        im = im.convert("RGBA")
        bg = Image.new("RGBA", im.size, (40, 40, 40, 255))
        return Image.alpha_composite(bg, im).convert("RGB")
    return im.convert("RGB")


def gate_logit(model, x, hint=0.5):
    """The trained gate's logit before the sigmoid (the override's `learned` term at hint 0.5)."""
    g = x[:, 699 : model.pre_end]
    s9 = model.head9(g)
    h = x[:, 0:1] * 0 + hint
    with torch.no_grad():
        return model.g2(torch.relu(model.g1(torch.cat([g, h, s9], 1))))[:, 0]


def base_of(model, x):
    """The trunk+head output with the gate removed, exactly as forward() computes the pre-gate value."""
    g = x[:, 699 : model.pre_end]
    s9 = model.head9(g)
    desc = x[:, :672].clone()
    z = [desc, x[:, 672:699], model._local(desc), s9]
    if getattr(model, "stats_trunk", False):
        z.append(g)
    return model.head(model.out(model.trunk(torch.cat(z, 1))))


def base_map(model, img, hint=0.5, tile=1024):
    """Full metalness map with the gate forced to 1, at this hint, so the hint slots stay correct."""
    real = model.gate
    model.gate = lambda x: torch.ones(x.shape[0], 1)
    try:
        with torch.no_grad():
            return INF.full_map(model, img, mode="circular", tile=tile, hint=hint)[2].numpy()
    finally:
        model.gate = real


def main():
    torch.set_num_threads(6)
    model, cfg = RUN.load_run(TAG, which=WHICH)
    model.eval()
    print(f"{TAG}/{WHICH}: {cfg['model']}, {model.n_params:,} params")

    splits = DT.make_splits()
    pts = EV.points_for("hold", splits)
    tgt = np.concatenate([p["tgt"] for p in pts], 0)
    lat = EV._descriptors(pts, "circular", True, model.needs_colour, False, hint=0.5)
    lat = EV.with_stats_head(model, lat, pts)

    bases, zs, refs = [], [], []
    with torch.no_grad():
        for s in range(0, len(lat), 8192):
            x = torch.from_numpy(np.asarray(lat[s : s + 8192], dtype=np.float32))
            bases.append(base_of(model, x).numpy())
            zs.append(gate_logit(model, x).numpy())
            refs.append(model.predict(x).numpy())
    base = np.concatenate(bases, 0)
    z = np.concatenate(zs, 0)
    ref = np.concatenate(refs, 0)
    print(f"holdout points {len(tgt)}   gate logit range {z.min():+.2f}..{z.max():+.2f}")
    print(f"reference (the shipped path): metalness MSE "
          f"{np.mean((ref[:, 2] - tgt[:, 2]) ** 2):.5f}")

    # --- external textures: base map and logit per image --------------------------------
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
            b = base_map(model, x, 0.5)
            hp = [q for q in (EXT / folder).iterdir()
                  if q.name.startswith(p.stem + "_XX_metalhint")]
            mask = None
            if hp:
                mask = np.asarray(Image.open(hp[0]).convert("L").resize(im.size, Image.NEAREST),
                                  dtype=np.float32) / 255.0
            ext.append(dict(name=p.name, folder=folder, base=b, z=zi, mask=mask))

    # --- metal-rich training materials, where a soft gate costs most -------------------
    sets = DT.load_sets()
    rich = []
    for i, e in enumerate(sets):
        _, _, _, m = DT.load_arrays(e)
        if float((m > 127).mean()) > 0.3:
            rich.append(i)
    rich = rich[:: max(1, len(rich) // 16)][:16]
    rich_rows = []
    for i in rich:
        e = sets[i]
        alb, rough, ao, metal = DT.load_arrays(e)
        H, W = metal.shape
        s = min(256, H, W)
        y0, x0 = (H - s) // 2, (W - s) // 2
        img = torch.from_numpy(alb[y0:y0 + s, x0:x0 + s].astype(np.float32) / 255.0).permute(2, 0, 1)
        gt = metal[y0:y0 + s, x0:x0 + s].astype(np.float32) / 255.0
        g54 = np.load(ROOT / "data" / "gstats.npy")[i]
        xg = torch.zeros(1, 753)
        xg[0, 0] = 0.5
        xg[0, 699:753] = torch.from_numpy(g54)
        zi = float(gate_logit(model, xg)[0])
        b = base_map(model, img, 0.5, tile=512)
        rich_rows.append(dict(base=b, gt=gt, z=zi))

    # --- the sweep: level = sigmoid((z - b) / T) ---------------------------------------
    shifts = [0.0, 1.0, 2.0, 3.0, 4.0]
    temps = [1.0, 1.5, 2.0, 3.0]
    print(f"\nlevel = sigmoid((z - b) / T);  z is the trained gate's logit, b shifts it closed")
    print(f"{'b':>4s} {'T':>4s} {'holdout metal MSE':>18s} {'ext no-metal':>13s} "
          f"{'stronghold':>11s} {'rock_snow':>10s} {'nord':>6s} {'ext steel':>10s}")
    rows = []
    for b in shifts:
        for T in temps:
            lvl = 1.0 / (1.0 + np.exp(-(z - b) / T))
            mse = float(np.mean((np.clip(base[:, 2] * lvl, 0, 1) - tgt[:, 2]) ** 2))

            def level(zi, b=b, T=T):
                return 1.0 / (1.0 + np.exp(-(zi - b) / T))

            nm = [float(np.clip(e["base"] * level(e["z"]), 0, 1).mean())
                  for e in ext if e["folder"] == "test_nometal"]
            ym = [float(np.clip(e["base"] * level(e["z"]), 0, 1).mean())
                  for e in ext if e["folder"] == "test_yesmetal"]
            named = {e["name"]: float(np.clip(e["base"] * level(e["z"]), 0, 1).mean())
                     for e in ext if e["name"] in NAMED}
            rows.append((b, T, mse, float(np.mean(nm)), named[NAMED[0]], named[NAMED[1]],
                         named[NAMED[2]], float(np.mean(ym))))
            print(f"{b:4.1f} {T:4.1f} {mse:18.5f} {np.mean(nm):13.3f} {named[NAMED[0]]:11.3f} "
                  f"{named[NAMED[1]]:10.3f} {named[NAMED[2]]:6.3f} {np.mean(ym):10.3f}")

    print("\nPareto front (no other row has both a lower metalness MSE and a lower external no-metal mean):")
    for r in rows:
        dominated = any((q[2] <= r[2] and q[3] <= r[3]) and (q[2] < r[2] or q[3] < r[3]) for q in rows)
        if not dominated:
            print(f"  b={r[0]:.1f} T={r[1]:.1f}: metal MSE {r[2]:.5f}, ext no-metal {r[3]:.3f}, "
                  f"stronghold {r[4]:.3f}, rock_snow {r[5]:.3f}, steel {r[7]:.3f}")


if __name__ == "__main__":
    main()
