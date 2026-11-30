"""Isolate the pathway that produces metalness on Tx_ex_stronghold_wall01.

The head says metalness mean 0.024 for this texture and every one of its nine numbers is inside the
training cloud, yet the trunk emits 0.40. So replace the pixel-level blocks (descriptor, chroma, local
operator) with the training median and keep the statistics: whatever metalness survives is the trunk's own
function of the same 54 numbers the head reads.

Same for a genuine metal (chainmail) and a genuine non-metal (cloth) as controls.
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
from gate_soften import gate_logit  # noqa: E402
from trunk_attrib import base_of  # noqa: E402

EXT = ROOT / "copyrighted_nocommit"
CASES = [("Tx_ex_stronghold_wall01.png", "external stone wall"), ("Tx_BM_rock_snow_01a.png", "external rock/snow"),
         ("TX_B_N_Nord_M_H02.BMP", "external hair"), ("AA3_cauldron", "metal object"),
         ("Chainmail003#1K", "chainmail"), ("Fabric075#1K", "cloth")]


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
    gstats = np.load(ROOT / "data" / "gstats.npy")
    med_stats = torch.from_numpy(np.median(gstats, 0).astype(np.float32))[None]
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
    sets = {e["set"]: e for e in DT.load_sets()}

    print(f"{tag}: trunk metalness (pre-gate) and the gate's own reading")
    print(f"  {'block replaced by median':34s} {'desc':>30s}")
    hdr = (f"  {'material':26s} {'all real':>9s} {'desc+chroma+local':>18s} "
           f"{'everything':>10s} {'gate':>6s} {'head metal':>10s}")
    print(hdr)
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
            x = torch.cat([desc, D.colour_feats(desc), g54.expand(16, 54)], 1)

        with torch.no_grad():
            real = float(base_of(model, x)[:, 2].mean())
            # pixel blocks replaced: keep only the statistics pathway
            xm = x.clone()
            xm[0, :699] = 0.0
            no_pixels = float(base_of(model, xm)[:, 2].mean())
            xm2 = xm.clone()
            xm2[0, 699:753] = med_stats
            all_med = float(base_of(model, xm2)[:, 2].mean())
            gate = float(model.gate(x)[0, 0])
            head = float(model.head9(x[:, 699:753])[0, 2])
        print(f"  {name[:26]:26s} {real:9.3f} {no_pixels:18.3f} {all_med:10.3f} "
              f"{gate:6.3f} {head:10.3f}  {kind}")


if __name__ == "__main__":
    main()
