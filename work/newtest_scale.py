"""Is the failure about content, or about pixel scale?

The descriptor is a fixed stencil in pixels with octaves out to +-256 px, and every training image was a
1K-2K scan. The new game textures are 64-512 px, where the largest octaves wrap around the whole image
and mean nothing. Run each one at its native size and upscaled to 512 and 1024, and see which of the two
explanations survives.
"""
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "work"))
from pbrnet import infer as INF  # noqa: E402
from pbrnet import runs as RUN  # noqa: E402

BASE = ROOT / "copyrighted_nocommit"
OUT = ROOT / "look" / "newtest"
OUT.mkdir(parents=True, exist_ok=True)
TAG = sys.argv[1] if len(sys.argv) > 1 else "r33_stat9hint2"
SIZES = [None, 512, 1024]


def font(size=13):
    try:
        return ImageFont.load_default(size=size)
    except Exception:
        return ImageFont.load_default()


def to_rgb(im):
    if im.mode in ("RGBA", "LA", "P"):
        im = im.convert("RGBA")
        bg = Image.new("RGBA", im.size, (40, 40, 40, 255))
        return Image.alpha_composite(bg, im).convert("RGB")
    return im.convert("RGB")


def label(img, text, height=18):
    strip = Image.new("RGB", (img.width, height), (18, 18, 18))
    ImageDraw.Draw(strip).text((4, 2), text, fill=(240, 240, 240), font=font())
    out = Image.new("RGB", (img.width, img.height + height), (18, 18, 18))
    out.paste(strip, (0, 0))
    out.paste(img, (0, height))
    return out


def gray(a):
    return Image.fromarray((np.clip(a, 0, 1) * 255.0 + 0.5).astype(np.uint8), "L").convert("RGB")


def predict(model, im, hint):
    x = torch.from_numpy(np.asarray(im, dtype=np.uint8).astype(np.float32) / 255.0).permute(2, 0, 1)
    with torch.no_grad():
        y = INF.full_map(model, x, mode="circular", tile=1024, hint=hint).permute(1, 2, 0).numpy()
    return y


def resize(im, size):
    if size is None:
        return im
    w, h = im.size
    k = size / max(w, h)
    if k <= 1:
        return im
    return im.resize((round(w * k), round(h * k)), Image.BILINEAR)


def score(mask, metal):
    hot, cold = mask > 0.5, mask <= 0.5
    iou = ((metal > 0.5) & hot).sum() / max(1, ((metal > 0.5) | hot).sum())
    rec = float(metal[hot].mean()) if hot.any() else float("nan")
    fp = float(metal[cold].mean()) if cold.any() else float("nan")
    return iou, rec, fp


def main():
    torch.set_num_threads(6)
    model, cfg = RUN.load_run(TAG)
    model.eval()
    print(f"{TAG}: {cfg['model']}, {model.n_params:,} params")

    for folder in ["test_yesmetal", "test_nometal"]:
        d = BASE / folder
        files = sorted(p for p in d.iterdir() if p.is_file() and "_XX_metalhint" not in p.name)
        print(f"\n=== {folder} ===")
        print(f"  {'image':38s} {'size':>9s}  {'mean@.5':>7s} {'frac>.5':>7s} {'IoU@.5':>6s} "
              f"{'rec@h1':>6s} {'fp@h1':>6s}")
        rows = []
        for p in files:
            hp = [q for q in d.iterdir() if q.name.startswith(p.stem + "_XX_metalhint")]
            hint_im = Image.open(hp[0]).convert("L") if hp else None
            base = to_rgb(Image.open(p))
            for size in SIZES:
                im = resize(base, size)
                mask = None
                if hint_im is not None:
                    mask = np.asarray(hint_im.resize(im.size, Image.NEAREST), dtype=np.float32) / 255.0
                y05 = predict(model, im, 0.5)[..., 2]
                y10 = predict(model, im, 1.0)[..., 2] if mask is not None else None
                line = (f"  {p.name[:38]:38s} {im.size[0]:4d}x{im.size[1]:<4d}  "
                        f"{y05.mean():7.3f} {float((y05 > 0.5).mean()):7.3f}")
                if mask is not None:
                    iou, _, _ = score(mask, y05)
                    _, rec, fp = score(mask, y10)
                    line += f" {iou:6.2f} {rec:6.2f} {fp:6.2f}"
                print(line)
                if size in (None, 1024):
                    tiles = [label(im.copy(), f"{p.name[:22]} {im.size[0]}x{im.size[1]}")]
                    if mask is not None:
                        tiles.append(label(gray(mask), "HINT"))
                    tiles.append(label(gray(y05), "metal @0.5"))
                    if y10 is not None:
                        tiles.append(label(gray(y10), "metal @hint1"))
                    rows.append(tiles)
        th = 200
        scaled = []
        for r in rows:
            s = []
            for t in r:
                k = th / max(1, t.height - 18)
                s.append(t.resize((max(1, round(t.width * k)), th), Image.LANCZOS))
            scaled.append(s)
        cw = max(t.width for r in scaled for t in r)
        sheet = Image.new("RGB", (4 * cw, len(scaled) * th), (12, 12, 12))
        for y, r in enumerate(scaled):
            for x, t in enumerate(r):
                sheet.paste(t, (x * cw, y * th))
        path = OUT / f"scale_{folder}.png"
        sheet.save(path)
        print(f"  wrote {path} ({sheet.width}x{sheet.height})")


if __name__ == "__main__":
    main()
