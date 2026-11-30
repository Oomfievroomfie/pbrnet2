"""Is the gate's metalness decision just "how smooth is the albedo"?

The gate reads 54 numbers, of which 27 are per-octave standard deviations. In the training libraries metal
surfaces are smooth and painted/detailed surfaces are not, so a gate can reach a good score on the
training materials by learning one proxy. If a single standard-deviation feature predicts the gate, then
the image-level metalness decision is that proxy, and nothing about "what metal looks like" is involved.
"""
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "work"))
from pbrnet import data as DT  # noqa: E402
from pbrnet import runs as RUN  # noqa: E402

TAG = sys.argv[1] if len(sys.argv) > 1 else "r33_stat9hint2"


def gate_of(model, stats54):
    x = torch.zeros(1, 753)
    x[0, 0] = 0.5
    x[0, 699:753] = torch.from_numpy(np.asarray(stats54, dtype=np.float32))
    with torch.no_grad():
        return float(model.gate(x)[0, 0])


def best_threshold(x, y):
    """Best single-feature threshold classifier accuracy, and the sign that works best."""
    best = (0.0, 0, 1.0)
    for sign in (1.0, -1.0):
        v = sign * x
        for t in np.unique(np.quantile(v, np.linspace(0.02, 0.98, 49))):
            acc = float(((v > t) == y).mean())
            if acc > best[0]:
                best = (acc, t, sign)
    return best


def main():
    torch.set_num_threads(6)
    model, cfg = RUN.load_run(TAG)
    model.eval()
    g = np.load(ROOT / "data" / "gstats.npy")
    names = [f"L{l//6}.{'rgb'[(l//2) % 3]}.{'std' if l % 2 else 'mean'}" for l in range(54)]
    gates = np.array([gate_of(model, g[i]) for i in range(len(g))])
    y = (gates > 0.5).astype(float)

    metal = []
    for e in DT.load_sets():
        _, _, _, m = DT.load_arrays(e)
        metal.append(float((m > 127).mean()))
    metal = np.array(metal)
    y_true = (metal > 0.01).astype(float)
    print(f"{TAG}: gate binary matches 'material contains metal' on "
          f"{float((y == y_true).mean()):.3f} of {len(y)} materials")

    print("\nsingle-feature predictors of the gate's own decision:")
    rows = []
    for j in range(54):
        acc, t, sign = best_threshold(g[:, j], y)
        rows.append((acc, names[j], t, sign))
    rows.sort(reverse=True)
    for acc, name, t, sign in rows[:8]:
        print(f"  {name:14s} accuracy {acc:.3f}  threshold {'>' if sign > 0 else '<'} {t:.4f}")

    # how monotone is the whole decision in the finest-octave std?
    for name in [rows[0][1], "L0.r.std", "L4.r.std", "L8.r.std"]:
        j = names.index(name)
        print(f"\ncorr(gate, {name}) = {np.corrcoef(gates, g[:, j])[0, 1]:+.3f}")
        print(f"corr(true metalness prevalence, {name}) = {np.corrcoef(metal, g[:, j])[0, 1]:+.3f}")

    # the same question on the game textures, where the proxy should break
    EXT = ROOT / "copyrighted_nocommit"
    sys.path.insert(0, str(ROOT / "work"))
    from build_stats import stats_from_image  # noqa: E402
    from PIL import Image  # noqa: E402

    def to_rgb(im):
        if im.mode in ("RGBA", "LA", "P"):
            im = im.convert("RGBA")
            bg = Image.new("RGBA", im.size, (40, 40, 40, 255))
            return Image.alpha_composite(bg, im).convert("RGB")
        return im.convert("RGB")

    acc, name, t, sign = rows[0]
    j = names.index(name)
    hit = 0
    n = 0
    for folder, expect in [("test_nometal", 0.0), ("test_yesmetal", 1.0)]:
        for p in sorted((EXT / folder).iterdir()):
            if "_XX_metalhint" in p.name or not p.is_file():
                continue
            im = to_rgb(Image.open(p))
            s = stats_from_image(torch.from_numpy(
                np.asarray(im, dtype=np.float32)[None].transpose(0, 3, 1, 2) / 255.0)).numpy()
            pred = float(sign * s[j] > t)
            hit += int(pred == expect)
            n += 1
    print(f"\nthe same single-feature rule on the {n} game textures: "
          f"{hit}/{n} correct ({hit / n:.3f}) where the operator says the folder")


if __name__ == "__main__":
    main()
