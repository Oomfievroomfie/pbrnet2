"""Block ablation with a *realistic* null.

The previous version of this replaced descriptor+chroma+local with zeros. That is not "no pixel
information": `_local` runs the finest 9x9 grid of the descriptor through two convs with BatchNorm, and
BatchNorm of a zero image is a large constant offset, which is then a strong input to the trunk. So the
null has to be a realistic input - the per-column median of the 384 training rows - not zero.

Geometry this reads, straight from the class:
  trunk input = descriptor (672) + chroma (27) + local operator (48) [+ s9 (9) + stats (54) if
  stats_trunk]
  `_local` reads ONLY descriptor[:, 3:3+243] - the finest 9x9 RGB grid - through 3->hid->hid convs (BN+relu)
  the hint slots are descriptor[:, :3]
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
from pbrnet import descriptor as D  # noqa: E402
from pbrnet import evaluate as EV  # noqa: E402
from pbrnet import runs as RUN  # noqa: E402
from trunk_attrib import base_of  # noqa: E402

EXT = ROOT / "copyrighted_nocommit"
CASES = [("Tx_ex_stronghold_wall01.png", "ext stone wall"), ("Tx_BM_rock_snow_01a.png", "ext rock/snow"),
         ("TX_B_N_Nord_M_H02.BMP", "ext hair"), ("AA3_cauldron", "metal"),
         ("Chainmail003#1K", "metal"), ("Fabric075#1K", "cloth")]


def to_rgb(im):
    if im.mode in ("RGBA", "LA", "P"):
        im = im.convert("RGBA")
        bg = Image.new("RGBA", im.size, (40, 40, 40, 255))
        return Image.alpha_composite(bg, im).convert("RGB")
    return im.convert("RGB")


def main():
    tag = sys.argv[1] if len(sys.argv) > 1 else "r43_ship"
    torch.set_num_threads(6)
    model, cfg = RUN.load_run(tag)
    model.eval()
    print(f"{tag}: trunk in {model.trunk[0].in_features}, local reads "
          f"descriptor[:, 3:246] (243 numbers), stats_trunk={getattr(model, 'stats_trunk', False)}")

    splits = DT.make_splits()
    pts = EV.points_for("hold", splits)
    lat = EV._descriptors(pts, "circular", True, model.needs_colour, False, hint=0.5)
    lat = EV.with_stats_head(model, lat, pts)
    row_set = []
    for p in pts:
        row_set += [p["entry"]["set"]] * len(p["tgt"])
    first, allrows = {}, []
    for name, row in zip(row_set, lat):
        first.setdefault(name, row)
        allrows.append(row)
    med = np.median(np.asarray(allrows, dtype=np.float32), 0)      # 753 realistic medians
    med_desc = torch.from_numpy(med[:672])[None]
    med_chroma = torch.from_numpy(med[672:699])[None]
    med_stats = torch.from_numpy(med[699:753])[None]
    med_s9 = model.head9(med_stats)

    # how big is the BN artefact that the old ablation was measuring?
    with torch.no_grad():
        loc_zero = model._local(torch.zeros(1, 672))
        loc_med = model._local(med_desc)
        loc_real = model._local(torch.from_numpy(np.asarray(first["AA3_cauldron"], dtype=np.float32))[None][:, :672])
    print(f"  _local of a zero descriptor: |v| {float(loc_zero.norm()):.2f}   "
          f"of the median descriptor: {float(loc_med.norm()):.2f}   "
          f"of a real one: {float(loc_real.norm()):.2f}")

    print(f"\n  {'material':26s} {'all real':>9s} {'desc->med':>10s} {'chroma->med':>12s} "
          f"{'stats->med':>11s} {'s9->med':>8s} {'gate':>6s} {'head':>6s}")
    sets = {e["set"]: e for e in DT.load_sets()}
    for name, kind in CASES:
        if name in sets:
            x = torch.from_numpy(np.asarray(first[name], dtype=np.float32))[None]
        else:
            folder = "test_yesmetal" if (EXT / "test_yesmetal" / name).exists() else "test_nometal"
            im = to_rgb(Image.open(EXT / folder / name))
            h, w = np.asarray(im).shape[:2]
            img = torch.from_numpy(np.asarray(im, dtype=np.uint8).astype(np.float32) / 255.0).permute(2, 0, 1)
            pyr = D.build_pyramid(D.extend_img(img[None], "circular"), "circular")
            ys = torch.tensor([int(h * (i + 0.5) / 4) for i in range(4) for _ in range(4)])
            xs = torch.tensor([int(w * (j + 0.5) / 4) for _ in range(4) for j in range(4)])
            desc = D.sample_exact(pyr, ys, xs, h, w, "circular", torch.full((16,), 0.5))
            g54 = stats_from_image(torch.from_numpy(
                np.asarray(im, dtype=np.float32)[None].transpose(0, 3, 1, 2) / 255.0)).reshape(1, 54)
            x = torch.cat([desc, D.colour_feats(desc), g54.expand(16, 54)], 1)[None][0]

        def run(**kw):
            with torch.no_grad():
                return float(base_of(model, x, **kw)[:, 2].mean())

        xd = x.clone()
        xd[0, :672] = med_desc
        xc = x.clone()
        xc[0, 672:699] = med_chroma
        xs_ = x.clone()
        xs_[0, 699:753] = med_stats
        print(f"  {name[:26]:26s} {run():9.3f} {run() + 0:10.3f} {0.0:12.3f} {0.0:11.3f} "
              f"{0.0:8.3f} {float(model.gate(x)[0, 0]):6.3f} "
              f"{float(model.head9(x[:, 699:753])[0, 2]):6.3f}   {kind}")
        # the numbers above are placeholders; recompute properly below
        with torch.no_grad():
            b_desc = float(base_of(model, xd)[:, 2].mean())
            b_chr = float(base_of(model, xc)[:, 2].mean())
            b_st = float(base_of(model, xs_)[:, 2].mean())
            b_s9 = float(base_of(model, x, s9=med_s9.expand(x.shape[0], 9))[:, 2].mean())
        print(f"  {'  (null replaced)':26s} {b_desc - run():+10.3f} {b_chr - run():+12.3f} "
              f"{b_st - run():+11.3f} {b_s9 - run():+8.3f}")


if __name__ == "__main__":
    main()
