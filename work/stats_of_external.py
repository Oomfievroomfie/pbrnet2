"""What does the nine-statistics head actually say about the textures the gate floods, and does the
trunk listen to it?

The head is fed the same 54 numbers as the gate and regresses [rough, AO, metal] x [mean, std, MAD] for
the whole texture. For the stone wall it says the metalness mean is ~0.07 while the trunk emits ~0.39, so
either the head is wrong on this input or the trunk is ignoring it. Both are checkable:

  * put each of the nine numbers in percentile context against the 384 training materials;
  * replace the head's output with the training-median vector and see how much the trunk's metalness
    moves - if it does not move, the trunk is not using the statistics head at all.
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

TAG = sys.argv[1] if len(sys.argv) > 1 else "r43_ship"
EXT = ROOT / "copyrighted_nocommit"
NAMES = ["Tx_ex_stronghold_wall01.png", "Tx_BM_rock_snow_01a.png", "TX_B_N_Nord_M_H02.BMP",
         "TX_A_Trollbone_cuirass08.BMP"]
LABELS = ["rough mean", "ao mean", "metal mean", "rough std", "ao std", "metal std",
          "rough mad", "ao mad", "metal mad"]


def to_rgb(im):
    if im.mode in ("RGBA", "LA", "P"):
        im = im.convert("RGBA")
        bg = Image.new("RGBA", im.size, (40, 40, 40, 255))
        return Image.alpha_composite(bg, im).convert("RGB")
    return im.convert("RGB")


def s9_of(model, g54):
    x = torch.zeros(1, 753)
    x[0, 0] = 0.5
    x[0, 699:753] = torch.from_numpy(np.asarray(g54, dtype=np.float32))
    with torch.no_grad():
        return model.head9(x[:, 699:753])[0].numpy()


def base_metal(model, img, g54, s9_override):
    """Trunk metalness at a 4x4 grid of real pixels, with the head's output optionally replaced."""
    from pbrnet import descriptor as D
    h, w = img.shape[-2:]
    pyr = D.build_pyramid(D.extend_img(img[None], "circular"), "circular")
    ys = torch.tensor([int(h * (i + 0.5) / 4) for i in range(4) for _ in range(4)])
    xs = torch.tensor([int(w * (j + 0.5) / 4) for _ in range(4) for j in range(4)])
    desc = D.sample_exact(pyr, ys, xs, h, w, "circular", torch.full((16,), 0.5))
    chroma = D.colour_feats(desc)
    g = torch.from_numpy(np.asarray(g54, dtype=np.float32))[None]
    s9 = torch.from_numpy(s9_override)[None].expand(16, 9) if s9_override is not None \
        else model.head9(g).expand(16, 9)
    z = [desc, chroma, model._local(desc), s9]
    if getattr(model, "stats_trunk", False):
        z.append(g.expand(16, 54))
    with torch.no_grad():
        return float(model.head(model.out(model.trunk(torch.cat(z, 1))))[:, 2].mean())


def main():
    torch.set_num_threads(6)
    model, cfg = RUN.load_run(TAG)
    model.eval()
    print(f"{TAG}: {cfg['model']}, {model.n_params:,} params")

    gstats = np.load(ROOT / "data" / "gstats.npy")
    train = np.stack([s9_of(model, gstats[i]) for i in range(len(gstats))])
    med = np.median(train, 0)
    print("training materials: the head's nine numbers, median / 5th / 95th percentile")
    for j, lab in enumerate(LABELS):
        print(f"  {lab:11s} {med[j]:7.3f}   [{np.percentile(train[:, j], 5):6.3f}, "
              f"{np.percentile(train[:, j], 95):6.3f}]")

    for name in NAMES:
        folder = "test_yesmetal" if (EXT / "test_yesmetal" / name).exists() else "test_nometal"
        im = to_rgb(Image.open(EXT / folder / name))
        a = np.asarray(im, dtype=np.float32)[None].transpose(0, 3, 1, 2) / 255.0
        g54 = stats_from_image(torch.from_numpy(a)).numpy().reshape(-1)
        s9 = s9_of(model, g54)
        pct = [100.0 * float((train[:, j] < s9[j]).mean()) for j in range(9)]
        hp = [q for q in (EXT / folder).iterdir() if q.name.startswith(Path(name).stem + "_XX_metalhint")]
        truth = float((np.asarray(Image.open(hp[0]).convert("L")) > 127).mean()) if hp else 0.0
        b_real = base_metal(model, torch.from_numpy(np.asarray(im, dtype=np.uint8).astype(np.float32) / 255.0).permute(2, 0, 1), g54, None)
        b_med = base_metal(model, torch.from_numpy(np.asarray(im, dtype=np.uint8).astype(np.float32) / 255.0).permute(2, 0, 1), g54, med)
        print(f"\n{name}  ({folder}, truth metal {truth:.3f})")
        print(f"  {'head output':12s} {'value':>7s} {'pctile':>8s}   (the training cloud spans p5-p95)")
        for j, lab in enumerate(LABELS):
            flag = "  <- outside" if pct[j] < 5 or pct[j] > 95 else ""
            print(f"  {lab:12s} {s9[j]:7.3f} {pct[j]:7.0f}%{flag}")
        print(f"  trunk metalness: with the head's own output {b_real:.3f}   "
              f"with the head's output replaced by the training median {b_med:.3f}   "
              f"moved {b_real - b_med:+.3f}")


if __name__ == "__main__":
    main()
