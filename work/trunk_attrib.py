"""Where does the trunk actually get its answer from? Weight-column norms per input block, and block
ablations on real pixels.

The trunk's first layer sees, in order: descriptor (672) + chroma (27) + local operator (48) + the nine
statistics-head numbers (9), plus the 54 raw statistics (54) in the r43 lineage. Two independent views of
the same question:

  * the norm of W1's columns for each block - a block the network ignores has weights driven to zero;
  * replace a block with the training-median vector and see how much the trunk's metalness moves.

Run on r43 (statistics in the trunk) and r33 (statistics only in the gate) to see whether adding the raw
statistics crowded out the nine derived numbers.
"""
import json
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

EXT = ROOT / "copyrighted_nocommit"
CHECK = [("AA3_cauldron", "metal object"), ("Chainmail003#1K", "chainmail"),
         ("Fabric075#1K", "cloth"), ("AA4_shoe", "shoe"),
         ("Tx_ex_stronghold_wall01.png", "external stone wall"),
         ("Tx_BM_rock_snow_01a.png", "external rock/snow")]


def to_rgb(im):
    if im.mode in ("RGBA", "LA", "P"):
        im = im.convert("RGBA")
        bg = Image.new("RGBA", im.size, (40, 40, 40, 255))
        return Image.alpha_composite(bg, im).convert("RGB")
    return im.convert("RGB")


def blocks(model):
    """Offsets of each input block in the trunk's input, from the model's own attributes."""
    b = {"descriptor": (0, 672), "chroma": (672, 699), "local": (699, 747), "s9": (747, 756)}
    if getattr(model, "stats_trunk", False):
        b["stats"] = (756, 810)
    assert sum(v[1] - v[0] for v in b.values()) == model.trunk[0].in_features, \
        (b, model.trunk[0].in_features)
    return b


def base_of(model, x, s9=None, stats=None):
    """The forward's pre-gate output with optional block substitutions."""
    g = x[:, 699:753] if stats is None else stats
    s9v = model.head9(g) if s9 is None else s9
    desc = x[:, :672].clone()
    z = [desc, x[:, 672:699], model._local(desc), s9v]
    if getattr(model, "stats_trunk", False):
        z.append(g)
    with torch.no_grad():
        return model.head(model.out(model.trunk(torch.cat(z, 1))))


def main():
    tag = sys.argv[1] if len(sys.argv) > 1 else "r43_ship"
    torch.set_num_threads(6)
    model, cfg = RUN.load_run(tag)
    model.eval()
    blocks_ = blocks(model)
    print(f"\n=== {tag} ({cfg['model']}, {model.n_params:,} params) ===")

    w = model.trunk[0].weight.detach()          # (out, in): columns are inputs
    col = w.norm(dim=0).numpy()
    tot = float((col ** 2).sum())
    print(f"\nW1 column norms by input block (share of squared norm):")
    for name, (a, b) in blocks_.items():
        seg = col[a:b]
        print(f"  {name:11s} {b - a:3d} cols  mean {seg.mean():7.4f}  min {seg.min():7.4f}  "
              f"max {seg.max():7.4f}   share {100 * (seg ** 2).sum() / tot:5.1f}%")
    print(f"  per-column share, normalised to the descriptor: ")
    for name, (a, b) in blocks_.items():
        print(f"    {name:11s} mean column norm / descriptor mean = "
              f"{col[a:b].mean() / col[:672].mean():.3f}")

    # ---- block ablations on real pixels ------------------------------------------------
    gstats = np.load(ROOT / "data" / "gstats.npy")
    med_stats = np.median(gstats, 0).astype(np.float32)
    med_s9 = model.head9(torch.from_numpy(med_stats)[None])
    splits = DT.make_splits()
    pts = EV.points_for("hold", splits)
    lat = EV._descriptors(pts, "circular", True, model.needs_colour, False, hint=0.5)
    lat = EV.with_stats_head(model, lat, pts)
    # _descriptors returns one row per *pixel*; pts is one dict per set/crop. Build the row -> set map,
    # otherwise every material below would be reading set #1's rows (which is what the first version of
    # this script did).
    row_set = []
    for p in pts:
        row_set += [p["entry"]["set"]] * len(p["tgt"])
    assert len(row_set) == lat.shape[0], (len(row_set), lat.shape)
    per_set = {}
    for name, row in zip(row_set, lat):
        per_set.setdefault(name, []).append(row)
    sets = {e["set"]: e for e in DT.load_sets()}
    print(f"\nholdout: {lat.shape[0]} pixel rows across {len(per_set)} materials")

    print(f"\nblock ablation: mean |change| in trunk metalness when a block is set to the "
          f"training median")
    print(f"  {'material':30s} {'base':>6s} {'s9->med':>8s} {'stats->med':>10s} {'both':>6s}")
    for name, kind in CHECK:
        if name in sets:
            x = torch.from_numpy(np.asarray(per_set[name], dtype=np.float32))
            g = None
        else:
            folder = "test_yesmetal" if (EXT / "test_yesmetal" / name).exists() else "test_nometal"
            im = to_rgb(Image.open(EXT / folder / name))
            h, wd = np.asarray(im).shape[:2]
            img = torch.from_numpy(np.asarray(im, dtype=np.uint8).astype(np.float32) / 255.0).permute(2, 0, 1)
            pyr = D.build_pyramid(D.extend_img(img[None], "circular"), "circular")
            ys = torch.tensor([int(h * (i + 0.5) / 4) for i in range(4) for _ in range(4)])
            xs = torch.tensor([int(wd * (j + 0.5) / 4) for _ in range(4) for j in range(4)])
            desc = D.sample_exact(pyr, ys, xs, h, wd, "circular", torch.full((16,), 0.5))
            g54 = stats_from_image(torch.from_numpy(
                np.asarray(im, dtype=np.float32)[None].transpose(0, 3, 1, 2) / 255.0)).reshape(1, 54)
            x = torch.cat([desc, D.colour_feats(desc), g54.expand(16, 54)], 1)
        if x.shape[1] != 753:
            raise SystemExit(f"expected 753 columns, got {x.shape[1]}")
        b0 = float(base_of(model, x)[:, 2].mean())
        b1 = float(base_of(model, x, s9=med_s9.expand(x.shape[0], 9))[:, 2].mean())
        b2 = float(base_of(model, x, stats=torch.from_numpy(med_stats)[None].expand(x.shape[0], 54))[:, 2].mean())
        b3 = float(base_of(model, x, s9=med_s9.expand(x.shape[0], 9),
                           stats=torch.from_numpy(med_stats)[None].expand(x.shape[0], 54))[:, 2].mean())
        print(f"  {name[:30]:30s} {b0:6.3f} {b1 - b0:+8.3f} {b2 - b0:+10.3f} {b3 - b0:+6.3f}")


if __name__ == "__main__":
    main()
