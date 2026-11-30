"""What value does the image-level gate give these textures, across runs, and what does the
nine-statistics head say instead?

`gate` is a 54 -> 32 -> 1 classifier. The model ALSO predicts the metalness mean of the image with the
nine-statistics head (s9[0..2] are the three means), trained as a regression against the true mean. So
there are two independent estimates of "how metallific is this image" available from the same 54 numbers,
and this compares them on the textures where the shipped gate goes wrong.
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
from pbrnet import runs as RUN  # noqa: E402

TAGS = ["r33_stat9hint2", "r40_gate", "r41_ng", "r42_gate_st", "r43_ship"]
EXT = ROOT / "copyrighted_nocommit"
NAMED = ["Tx_ex_stronghold_wall01.png", "Tx_BM_rock_snow_01a.png", "TX_B_N_Nord_M_H02.BMP"]


def to_rgb(im):
    if im.mode in ("RGBA", "LA", "P"):
        im = im.convert("RGBA")
        bg = Image.new("RGBA", im.size, (40, 40, 40, 255))
        return Image.alpha_composite(bg, im).convert("RGB")
    return im.convert("RGB")


def gate_and_s9(model, g54, hint=0.5):
    x = torch.zeros(1, 753)
    x[0, 0] = hint
    x[0, 699:753] = torch.from_numpy(np.asarray(g54, dtype=np.float32))
    with torch.no_grad():
        gate = float(model.gate(x)[0, 0])
        s9 = model.head9(x[:, 699:753])[0].numpy()
    return gate, s9


def main():
    torch.set_num_threads(6)
    rows = []
    for name in NAMED:
        folder = "test_yesmetal" if (EXT / "test_yesmetal" / name).exists() else "test_nometal"
        p = EXT / folder / name
        im = to_rgb(Image.open(p))
        a = np.asarray(im, dtype=np.float32)[None].transpose(0, 3, 1, 2) / 255.0
        g = stats_from_image(torch.from_numpy(a)).numpy()[0]
        hp = [q for q in (EXT / folder).iterdir() if q.name.startswith(Path(name).stem + "_XX_metalhint")]
        truth = float((np.asarray(Image.open(hp[0]).convert("L")) > 127).mean()) if hp else 0.0
        row = dict(name=name, folder=folder, size=f"{im.width}x{im.height}", truth=truth)
        for tag in TAGS:
            model, _ = RUN.load_run(tag)
            model.eval()
            gate, s9 = gate_and_s9(model, g)
            row[tag] = (gate, float(s9[2]), float(s9[5]))
        rows.append(row)

    for r in rows:
        print(f"\n{r['name']}  ({r['folder']}, {r['size']}, truth metal {r['truth']:.3f})")
        print(f"  {'run':16s} {'gate':>6s} {'s9 metal mean':>14s} {'s9 metal std':>13s}")
        for tag in TAGS:
            gate, mean, std = r[tag]
            print(f"  {tag:16s} {gate:6.3f} {mean:14.3f} {std:13.3f}")

    # how well do the two estimates rank the training materials by true metalness?
    print("\ntraining materials (384): correlation of each estimate with the true metalness mean")
    sets = DT.load_sets()
    gstats = np.load(ROOT / "data" / "gstats.npy")
    truth = []
    for e in sets:
        _, _, _, m = DT.load_arrays(e)
        truth.append(float((m > 127).mean()))
    truth = np.array(truth)
    for tag in TAGS:
        model, _ = RUN.load_run(tag)
        model.eval()
        gates, means = [], []
        for i in range(len(sets)):
            gate, s9 = gate_and_s9(model, gstats[i])
            gates.append(gate)
            means.append(float(s9[2]))
        gates, means = np.array(gates), np.array(means)
        print(f"  {tag:16s} gate {np.corrcoef(gates, truth)[0, 1]:+.3f}   "
              f"s9 mean {np.corrcoef(means, truth)[0, 1]:+.3f}   "
              f"MAE gate {np.abs(gates - truth).mean():.4f}  "
              f"MAE s9 {np.abs(means - truth).mean():.4f}")


if __name__ == "__main__":
    main()
