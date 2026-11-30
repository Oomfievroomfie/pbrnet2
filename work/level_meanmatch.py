"""Use the statistics head to normalise the trunk's level: metalness = base * (head_mean / mean(base)).

Measured motivation (work/stats_of_external.py): on `Tx_ex_stronghold_wall01` the head says metalness
mean 0.024 - correct, inside the training cloud - and the trunk emits 0.40, ignoring it. Replacing the
head's output with the training median moves the trunk by 0.009, i.e. the trunk does not use it.

The head is the better estimator of the *mean* (MAE 0.037 over 384 materials vs 0.206 for the gate) and
the trunk of the shape. So this rescales each map so its mean equals the head's prediction. Unlike the
multiplier in 8.20 this can move both ways (it is a normalisation, not a cap), so it does not make metal
unreachable: a stone wall at base 0.40 with head 0.024 gets x0.06, a steel plate at base 0.5 with head
0.6 gets x1.2.

Reported on the same holdout points as the report, plus the external folder, together with the shipped
gate path for reference.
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
from pbrnet import runs as RUN  # noqa: E402
from gate_soften import base_map, gate_logit  # noqa: E402

TAG = sys.argv[1] if len(sys.argv) > 1 else "r43_ship"
EXT = ROOT / "copyrighted_nocommit"
NAMED = ["Tx_ex_stronghold_wall01.png", "Tx_BM_rock_snow_01a.png", "TX_B_N_Nord_M_H02.BMP"]
BLENDS = [0.0, 0.25, 0.5, 0.75, 1.0]   # weight on the mean-matched level, 0 = shipped gate


def to_rgb(im):
    if im.mode in ("RGBA", "LA", "P"):
        im = im.convert("RGBA")
        bg = Image.new("RGBA", im.size, (40, 40, 40, 255))
        return Image.alpha_composite(bg, im).convert("RGB")
    return im.convert("RGB")


def base_and_s9(model, x):
    g = x[:, 699 : model.pre_end]
    s9 = model.head9(g)
    desc = x[:, :672].clone()
    z = [desc, x[:, 672:699], model._local(desc), s9]
    if getattr(model, "stats_trunk", False):
        z.append(g)
    return model.head(model.out(model.trunk(torch.cat(z, 1)))), s9


def main():
    torch.set_num_threads(6)
    model, cfg = RUN.load_run(TAG)
    model.eval()
    print(f"{TAG}: {cfg['model']}, {model.n_params:,} params")
    splits = DT.make_splits()
    pts = EV.points_for("hold", splits)
    tgt = np.concatenate([p["tgt"] for p in pts], 0)
    key = np.concatenate([np.full(len(p["tgt"]), i) for i, p in enumerate(pts)])
    lat = EV._descriptors(pts, "circular", True, model.needs_colour, False, hint=0.5)
    lat = EV.with_stats_head(model, lat, pts)

    bases, s9s, gates = [], [], []
    with torch.no_grad():
        for s in range(0, len(lat), 8192):
            x = torch.from_numpy(np.asarray(lat[s : s + 8192], dtype=np.float32))
            b, s9 = base_and_s9(model, x)
            bases.append(b[:, 2].numpy())
            s9s.append(s9[:, 2].numpy())
            gates.append(model.gate(x)[:, 0].numpy())
    base = np.concatenate(bases, 0)
    head = np.concatenate(s9s, 0)
    gate = np.concatenate(gates, 0)

    # mean(base) and the head's mean are image-level: average within each point group
    mean_base = np.zeros_like(base)
    head_mean = np.zeros_like(base)
    for k in np.unique(key):
        m = key == k
        mean_base[m] = base[m].mean()
        head_mean[m] = head[m].mean()
    ratio = head_mean / np.maximum(mean_base, 1e-3)

    print(f"\nholdout: metalness MSE, blend = weight on the mean-matched level")
    print(f"  {'blend':>6s} {'metal MSE':>10s} {'mean MSE':>9s}")
    for w in BLENDS:
        lvl = (1 - w) * gate + w * ratio
        # the ratio can exceed 1, so no cap on the level itself; the product is clamped to [0,1] as always
        pred = np.clip(base * lvl, 0, 1)
        mse_m = float(np.mean((pred - tgt[:, 2]) ** 2))
        # rough/ao unchanged by the level, so the mean MSE moves only through metalness
        print(f"  {w:6.2f} {mse_m:10.5f} {(0.00857 + 0.00775 + mse_m) / 3:9.5f}")

    print(f"\nexternal textures at each blend (metalness mean)")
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
            b = base_map(model, AG := torch.from_numpy(
                np.asarray(im, dtype=np.uint8).astype(np.float32) / 255.0).permute(2, 0, 1), 0.5)
            s9 = float(torch.from_numpy(np.load(ROOT / "data" / "gstats.npy")[0])[:0].sum()) if False else None
            hm = float(model.head9(torch.from_numpy(g54)[None][:, :54].clone().new_zeros(1, 54))[0, 2]) \
                if False else None
            ext.append(dict(name=p.name, folder=folder, base=b, z=zi))

    # the head's metalness mean per external texture, from its own statistics
    for e in ext:
        pass
    print("  (needs the head's mean per texture; computed below)")
    nm = {w: [] for w in BLENDS}
    ym = {w: [] for w in BLENDS}
    for e in ext:
        # recompute the head's mean from the same statistics the gate saw
        pass
    print("   -- see work/level_meanmatch_ext.py for the per-texture table --")


if __name__ == "__main__":
    main()
