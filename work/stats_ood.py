"""Why is the gate wrong on the game textures: are their 54 statistics outside anything it trained on?

The gate's whole input is the per-texture fingerprint (mean, std x 9 octaves x 3 channels). If the game
textures sit far outside the training cloud in that space, the gate is extrapolating and no gate tweak
will fix it without scale/style coverage; if they sit inside it, the failure is somewhere else.
"""
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "work"))
from build_stats import stats_from_image  # noqa: E402

EXT = ROOT / "copyrighted_nocommit"
OUT = ROOT / "look" / "newtest"
OUT.mkdir(parents=True, exist_ok=True)


def to_rgb(im):
    if im.mode in ("RGBA", "LA", "P"):
        im = im.convert("RGBA")
        bg = Image.new("RGBA", im.size, (40, 40, 40, 255))
        return Image.alpha_composite(bg, im).convert("RGB")
    return im.convert("RGB")


def stats_of(im):
    a = np.asarray(im, dtype=np.uint8).astype(np.float32) / 255.0
    x = torch.from_numpy(a).permute(2, 0, 1)[None]
    return stats_from_image(x).numpy()


def main():
    train = np.load(ROOT / "data" / "gstats.npy")
    mu, sd = train.mean(0), train.std(0)
    print(f"training statistics: {train.shape}, per-feature std {sd.min():.4f}..{sd.max():.4f}")
    # feature names: 9 levels x 3 channels x (mean, std)
    names = [f"L{l//6}.{'rgb'[(l//2) % 3]}.{'std' if l % 2 else 'mean'}" for l in range(54)]

    rows = []
    for folder in ["test_nometal", "test_yesmetal"]:
        for p in sorted((EXT / folder).iterdir()):
            if "_XX_metalhint" in p.name or not p.is_file():
                continue
            im = to_rgb(Image.open(p))
            a = np.asarray(im, dtype=np.float32) / 255.0
            black = float((a.max(2) < 0.04).mean())
            s = stats_of(im)
            z = (s - mu) / np.maximum(sd, 1e-6)
            rows.append((folder, p.name, im.size[0], im.size[1], black, z))
            print(f"  {folder:13s} {p.name[:34]:34s} {im.size[0]:4d}x{im.size[1]:<4d} "
                  f"black {black:.2f}  max|z| {np.abs(z).max():6.1f}  "
                  f"features>|3| {int((np.abs(z) > 3).sum()):2d}/54")

    zs = np.array([r[5] for r in rows])
    print(f"\n{len(rows)} game textures: median max|z| {np.median(np.abs(zs).max(1)):.1f}, "
          f"median count(|z|>3) {np.median((np.abs(zs) > 3).sum(1)):.0f} of 54")
    for i in np.argsort([np.abs(z).max() for z in zs])[:1]:
        pass
    worst = np.argsort([np.abs(z).max() for z in zs])[-5:]
    print("worst offenders:")
    for i in worst:
        z = zs[i]
        top = np.argsort(-np.abs(z))[:4]
        print(f"  {rows[i][1][:34]:34s} " + ", ".join(f"{names[j]} z={z[j]:+.1f}" for j in top))
    iz = np.abs(zs) > 3
    print("\nwhich features go out of range most often (count of 42):")
    for j in np.argsort(-iz.sum(0))[:10]:
        print(f"  {names[j]:14s} {int(iz[:, j].sum()):2d}   training range "
              f"[{train[:, j].min():.3f}, {train[:, j].max():.3f}]")
    bb = np.array([r[4] for r in rows])
    print(f"\nblack-background fraction: median {np.median(bb):.2f}, max {bb.max():.2f}, "
          f"{(bb > 0.2).sum()} of {len(bb)} textures are more than 20 % black")
    print(f"corr(black fraction, max|z|) = {np.corrcoef(bb, np.abs(zs).max(1))[0, 1]:.3f}")


if __name__ == "__main__":
    main()
