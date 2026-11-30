"""Clamp the statistics head's six std/MAD outputs to their physically possible range, and measure.

head9 computes the three means through a sigmoid (so they are already in [0, 1]) but the six std/MAD
outputs through exp(), which has no ceiling. On `Tx_BM_rock_snow_01a` it returns metal std 1.138 and MAD
0.906 - impossible for a field bounded by [0, 1], where std <= 0.5 and MAD <= 0.5 - and the trunk listens
to those numbers (replacing them with the training median moves its metalness by 0.45).

So: clamp the six to [0, 0.5], at inference, no retraining, and measure holdout + external.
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
from gate_soften import base_map, gate_logit  # noqa: E402

TAG = sys.argv[1] if len(sys.argv) > 1 else "r43_ship"
EXT = ROOT / "copyrighted_nocommit"
NAMED = ["Tx_ex_stronghold_wall01.png", "Tx_BM_rock_snow_01a.png", "TX_B_N_Nord_M_H02.BMP"]
CAP = 0.5


def to_rgb(im):
    if im.mode in ("RGBA", "LA", "P"):
        im = im.convert("RGBA")
        bg = Image.new("RGBA", im.size, (40, 40, 40, 255))
        return Image.alpha_composite(bg, im).convert("RGB")
    return im.convert("RGB")


def forward_with(model, x, clamp):
    """The model's forward with the head's std/MAD columns optionally clamped."""
    g = x[:, 699 : model.pre_end]
    s9 = model.head9(g)
    if clamp:
        s9 = torch.cat([s9[:, :3], s9[:, 3:].clamp(max=CAP)], 1)
    desc = x[:, :672].clone()
    z = [desc, x[:, 672:699], model._local(desc), s9]
    if getattr(model, "stats_trunk", False):
        z.append(g)
    base = model.head(model.out(model.trunk(torch.cat(z, 1))))
    level = model.gate(x)
    return torch.cat([base[:, :2], base[:, 2:3] * level], 1)


def main():
    torch.set_num_threads(6)
    model, cfg = RUN.load_run(TAG)
    model.eval()
    print(f"{TAG}: {cfg['model']}, {model.n_params:,} params")
    splits = DT.make_splits()
    pts = EV.points_for("hold", splits)
    tgt = np.concatenate([p["tgt"] for p in pts], 0)
    lat = EV._descriptors(pts, "circular", True, model.needs_colour, False, hint=0.5)
    lat = EV.with_stats_head(model, lat, pts)

    for clamp in (False, True):
        outs = []
        with torch.no_grad():
            for s in range(0, len(lat), 8192):
                x = torch.from_numpy(np.asarray(lat[s : s + 8192], dtype=np.float32))
                outs.append(forward_with(model, x, clamp).numpy())
        out = np.concatenate(outs, 0)
        mse = [float(np.mean((out[:, c] - tgt[:, c]) ** 2)) for c in range(3)]
        print(f"  s9 clamped: {str(clamp):5s}  hold MSE r/ao/m "
              f"{mse[0]:.5f} {mse[1]:.5f} {mse[2]:.5f}   mean {np.mean(mse):.5f}")

    print(f"\nexternal textures: metalness mean with and without the clamp")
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
            with torch.no_grad():
                raw = INF.full_map(model, x, mode="circular", tile=1024, hint=0.5)[2].mean()
            base = base_map(model, x, 0.5)
            lvl = 1.0 / (1.0 + np.exp(-(zi + model.gate_shift)))
            # the clamped level: the head's metal mean is unaffected by the clamp, so only the base moves;
            # recompute the base with clamped s9 on the whole image by patching head9 for one pass
            real = model.head9
            model.head9 = lambda gg: torch.cat([real(gg)[:, :3], real(gg)[:, 3:].clamp(max=CAP)], 1)
            try:
                bclamp = base_map(model, x, 0.5)
            finally:
                model.head9 = real
            ext.append(dict(name=p.name, folder=folder, raw=float(raw),
                            clamp=float(np.clip(bclamp * lvl, 0, 1).mean())))

    for e in ext:
        if e["name"] in NAMED:
            print(f"  {e['name']:30s} {e['raw']:.3f} -> {e['clamp']:.3f}")
    nm_raw = np.mean([e["raw"] for e in ext if e["folder"] == "test_nometal"])
    nm_cl = np.mean([e["clamp"] for e in ext if e["folder"] == "test_nometal"])
    ym_raw = np.mean([e["raw"] for e in ext if e["folder"] == "test_yesmetal"])
    ym_cl = np.mean([e["clamp"] for e in ext if e["folder"] == "test_yesmetal"])
    print(f"  no-metal folder {nm_raw:.3f} -> {nm_cl:.3f}    steel folder {ym_raw:.3f} -> {ym_cl:.3f}")


if __name__ == "__main__":
    main()
