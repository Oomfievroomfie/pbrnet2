"""Acceptance test for the image-level gate: is it a number, and is it right?

Printed for one run:
  * over the 384 training materials: correlation and MAE of the gate against the true metalness
    prevalence, and how many materials land strictly between 0.1 and 0.9 (a saturated gate is 0 or 1);
  * the three external textures where the shipped gate is known to be wrong, with the operator's truth.

Criteria fixed before the run: holdout mean MSE not worse than r43's 0.00689 by more than 10 %, gate MAE
over the 384 materials clearly better than the 0.14-0.21 the binary-trained gate gets, at least a
quarter of the materials strictly between, and the two over-open external textures below 0.20.

Usage: python work/gate_check.py <tag> [which]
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

EXT = ROOT / "copyrighted_nocommit"
NAMED = ["Tx_ex_stronghold_wall01.png", "Tx_BM_rock_snow_01a.png", "TX_B_N_Nord_M_H02.BMP"]


def to_rgb(im):
    if im.mode in ("RGBA", "LA", "P"):
        im = im.convert("RGBA")
        bg = Image.new("RGBA", im.size, (40, 40, 40, 255))
        return Image.alpha_composite(bg, im).convert("RGB")
    return im.convert("RGB")


def gate_of(model, g54, hint=0.5):
    x = torch.zeros(1, 753)
    x[0, 0] = hint
    x[0, 699:753] = torch.from_numpy(np.asarray(g54, dtype=np.float32))
    with torch.no_grad():
        return float(model.gate(x)[0, 0])


def main():
    tag = sys.argv[1]
    which = sys.argv[2] if len(sys.argv) > 2 else "best"
    torch.set_num_threads(6)
    model, cfg = RUN.load_run(tag, which=which)
    model.eval()
    print(f"{tag}/{which}: {cfg['model']}, {model.n_params:,} params")

    gstats = np.load(ROOT / "data" / "gstats.npy")
    sets = DT.load_sets()
    truth = []
    for e in sets:
        _, _, _, m = DT.load_arrays(e)
        truth.append(float((m > 127).mean()))
    truth = np.array(truth)
    gates = np.array([gate_of(model, gstats[i]) for i in range(len(sets))])
    between = ((gates >= 0.1) & (gates <= 0.9)).sum()
    print(f"\n384 training materials")
    print(f"  corr(gate, true metalness mean) {np.corrcoef(gates, truth)[0, 1]:+.3f}")
    print(f"  MAE {np.abs(gates - truth).mean():.4f}   mean gate {gates.mean():.3f} "
          f"(true mean {truth.mean():.3f})")
    print(f"  strictly between 0.1 and 0.9: {between} of {len(gates)}")

    print(f"\nexternal textures where the shipped gate over-opens (truth metal 0)")
    for name in NAMED:
        folder = "test_yesmetal" if (EXT / "test_yesmetal" / name).exists() else "test_nometal"
        im = to_rgb(Image.open(EXT / folder / name))
        a = np.asarray(im, dtype=np.float32)[None].transpose(0, 3, 1, 2) / 255.0
        g = stats_from_image(torch.from_numpy(a)).numpy()[0]
        print(f"  {name:30s} gate {gate_of(model, g):.3f}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
