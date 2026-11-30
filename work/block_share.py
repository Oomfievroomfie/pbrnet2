"""How much of the trunk's first-layer pre-activation does each input block contribute?

Weight norms say a block is small; this says whether it matters for *these* inputs. The first layer is
affine, so each block's contribution is exactly W1[:, block] @ x[block] and the blocks can be compared
directly - including for the one texture where the nine numbers dominate.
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
from trunk_attrib import blocks  # noqa: E402

EXT = ROOT / "copyrighted_nocommit"
EXT_NAMES = ["Tx_ex_stronghold_wall01.png", "Tx_BM_rock_snow_01a.png",
             "TX_B_N_Nord_M_H02.BMP", "TX_A_Steel_gauntlet.bmp"]
TRAIN_NAMES = ["AA3_cauldron", "Chainmail003#1K", "Fabric075#1K"]


def to_rgb(im):
    if im.mode in ("RGBA", "LA", "P"):
        im = im.convert("RGBA")
        bg = Image.new("RGBA", im.size, (40, 40, 40, 255))
        return Image.alpha_composite(bg, im).convert("RGB")
    return im.convert("RGB")


def assemble(model, x753):
    """The trunk's actual input vector, built the way the forward builds it."""
    g = x753[:, 699:753]
    s9 = model.head9(g)
    desc = x753[:, :672].clone()
    z = [desc, x753[:, 672:699], model._local(desc), s9]
    if getattr(model, "stats_trunk", False):
        z.append(g)
    return torch.cat(z, 1)


def main():
    tag = sys.argv[1] if len(sys.argv) > 1 else "r43_ship"
    torch.set_num_threads(6)
    model, cfg = RUN.load_run(tag)
    model.eval()
    bl = blocks(model)
    W = model.trunk[0].weight.detach()
    print(f"{tag}: {cfg['model']}")
    print(f"\nshare of the first layer's pre-activation, by input block (mean over real pixels)")
    hdr = f"  {'material':30s}" + "".join(f"{k[:9]:>10s}" for k in bl) + f"{'total |pre|':>11s}"
    print(hdr)

    splits = DT.make_splits()
    pts = EV.points_for("hold", splits)
    lat = EV._descriptors(pts, "circular", True, model.needs_colour, False, hint=0.5)
    lat = EV.with_stats_head(model, lat, pts)
    row_set = []
    for p in pts:
        row_set += [p["entry"]["set"]] * len(p["tgt"])
    first = {}
    for name, row in zip(row_set, lat):
        first.setdefault(name, row)

    rows = []
    for name in TRAIN_NAMES:
        rows.append((name, torch.from_numpy(np.asarray(first[name], dtype=np.float32))[None]))
    for name in EXT_NAMES:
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
        x = torch.cat([desc, D.colour_feats(desc), g54.expand(16, 54)], 1)
        rows.append((name, x[None, 0]))

    for name, x753 in rows:
        with torch.no_grad():
            z = assemble(model, x753)
            pre_total = (z @ W.T)[0]
            parts = {}
            for k, (a, b) in bl.items():
                parts[k] = (z[:, a:b] @ W[:, a:b].T)[0]
        tot = float(pre_total.norm())
        line = f"  {name[:30]:30s}"
        for k in bl:
            line += f"{100 * float(parts[k].norm()) / tot:9.0f}%"
        line += f"{tot:11.2f}"
        print(line)
        # signed contribution, which is what drives the output
        line = f"  {'  (signed mean)':30s}"
        for k in bl:
            line += f"{float(parts[k].mean()):+10.2f}"
        print(line)


if __name__ == "__main__":
    main()
