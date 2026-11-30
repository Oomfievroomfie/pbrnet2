"""What is (c) - the trunk's own function of the 54 statistics - actually keyed on?

The trunk's pre-gate metalness comes from a weighted combination of the 54 raw statistics (measured with
work/pathway_stone.py: on the stone wall, zeroing descriptor+chroma+local leaves 0.404 of 0.402). So for
each of the 384 training materials, take the trunk's pre-gate metalness mean and regress it against the 54
statistics, one at a time, and see what it tracks. Then look at where the stone wall sits in those
features.

Layout of the 54 (build_stats.py): per level [mean r, mean g, mean b, std r, std g, std b].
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
from trunk_attrib import base_of  # noqa: E402

EXT = ROOT / "copyrighted_nocommit"
NAMES = ["Tx_ex_stronghold_wall01.png", "Tx_BM_rock_snow_01a.png", "TX_B_N_Nord_M_H02.BMP"]


def to_rgb(im):
    if im.mode in ("RGBA", "LA", "P"):
        im = im.convert("RGBA")
        bg = Image.new("RGBA", im.size, (40, 40, 40, 255))
        return Image.alpha_composite(bg, im).convert("RGB")
    return im.convert("RGB")


def label(j):
    return f"L{j // 6}.{'rgb'[j % 3]}.{'std' if (j % 6) >= 3 else 'mean'}"


def main():
    tag = sys.argv[1] if len(sys.argv) > 1 else "r43_ship"
    torch.set_num_threads(6)
    model, cfg = RUN.load_run(tag)
    model.eval()
    sets = DT.load_sets()
    gstats = np.load(ROOT / "data" / "gstats.npy")
    splits = DT.make_splits()
    pts = EV.points_for("hold", splits)
    lat = EV._descriptors(pts, "circular", True, model.needs_colour, False, hint=0.5)
    lat = EV.with_stats_head(model, lat, pts)
    row_set = []
    for p in pts:
        row_set += [p["entry"]["set"]] * len(p["tgt"])
    acc = {}
    bases = {}
    with torch.no_grad():
        for s in range(0, lat.shape[0], 16384):
            x = torch.from_numpy(np.asarray(lat[s : s + 16384], dtype=np.float32))
            b = base_of(model, x)[:, 2].numpy()
            for name, v in zip(row_set[s : s + 16384], b):
                acc.setdefault(name, []).append(v)
    for name, v in acc.items():
        bases[name] = float(np.mean(v))
    order = [e["set"] for e in sets]
    base_mean = np.array([bases[n] for n in order])
    truth = []
    for e in sets:
        _, _, _, m = DT.load_arrays(e)
        truth.append(float((m > 127).mean()))
    truth = np.array(truth)

    print(f"{tag}: {len(order)} materials, trunk pre-gate metalness mean "
          f"{base_mean.mean():.3f} (true metalness mean {truth.mean():.3f})")
    print(f"  corr(base mean, true metalness mean) {np.corrcoef(base_mean, truth)[0, 1]:+.3f}")
    rows = []
    for j in range(54):
        g = gstats[:, j]
        if g.std() < 1e-8:
            continue
        rows.append((float(np.corrcoef(g, base_mean)[0, 1]), j))
    rows.sort(key=lambda t: -abs(t[0]))
    print("\n  the ten statistics that most predict the trunk's metalness:")
    for c, j in rows[:10]:
        print(f"    {label(j):14s} corr {c:+.3f}")

    print("\n  where the external textures sit on those features (percentile among 384 materials):")
    hdr = "  " + " " * 30 + "".join(f"{label(j)[:9]:>11s}" for _, j in rows[:5])
    print(hdr)
    for name in NAMES:
        folder = "test_yesmetal" if (EXT / "test_yesmetal" / name).exists() else "test_nometal"
        im = to_rgb(Image.open(EXT / folder / name))
        g54 = stats_from_image(torch.from_numpy(
            np.asarray(im, dtype=np.float32)[None].transpose(0, 3, 1, 2) / 255.0)).reshape(-1)
        line = f"  {name[:30]:30s}"
        for _, j in rows[:5]:
            pct = 100.0 * float((gstats[:, j] < g54[j]).mean())
            line += f"{pct:10.0f}%"
        print(line)


if __name__ == "__main__":
    main()
