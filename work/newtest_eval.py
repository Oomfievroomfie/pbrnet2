"""Run the shippable model on the out-of-input game textures and put the metalness maps next to the
operator's hints.

Two questions, in the order that matters:
  * on the no-metal folder, does it invent metal anywhere (hint 0.5, the default)?
  * on the real-metal folder, does it find the metal structure, and does the control hint rescue it?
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
HINTS = (0.5, 1.0)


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


def run(model, path, hint):
    im = to_rgb(Image.open(path))
    x = torch.from_numpy(np.asarray(im, dtype=np.uint8).astype(np.float32) / 255.0).permute(2, 0, 1)
    with torch.no_grad():
        y = INF.full_map(model, x, mode="circular", tile=512, hint=hint).permute(1, 2, 0).numpy()
    return im, y


def main():
    torch.set_num_threads(6)
    model, cfg = RUN.load_run(TAG)
    model.eval()
    print(f"{TAG}: {cfg['model']}, {model.n_params:,} params")

    for folder in ["test_nometal", "test_yesmetal"]:
        d = BASE / folder
        files = sorted(p for p in d.iterdir() if p.is_file() and "_XX_metalhint" not in p.name)
        rows = []
        print(f"\n=== {folder} ({len(files)} images) ===")
        for p in files:
            hint_path = [q for q in d.iterdir() if q.name.startswith(p.stem + "_XX_metalhint")]
            mask = None
            if hint_path:
                mask = np.asarray(Image.open(hint_path[0]).convert("L"), dtype=np.float32) / 255.0
            outs = {}
            for hint in HINTS:
                im, y = run(model, p, hint)
                outs[hint] = y
            im0 = im
            m05, m10 = outs[0.5][..., 2], outs[1.0][..., 2]
            line = f"  {p.name:44s} {im0.size[0]:4d}x{im0.size[1]:<4d} metal@0.5 mean {m05.mean():.3f} " \
                   f"max {m05.max():.3f} frac>.5 {float((m05 > 0.5).mean()):.3f}"
            if mask is not None:
                # the hint is the operator's binary metalness: score the structure against it
                hot, cold = mask > 0.5, mask <= 0.5
                iou = ((m05 > 0.5) & hot).sum() / max(1, ((m05 > 0.5) | hot).sum())
                iou1 = ((m10 > 0.5) & hot).sum() / max(1, ((m10 > 0.5) | hot).sum())
                line += (f" | hint {float(hot.mean()):.2f} metal  IoU@0.5 {iou:.2f} @hint1 {iou1:.2f}"
                         f"  rec@hint1 {float(m10[hot].mean()):.2f} fp@hint1 {float(m10[cold].mean()):.3f}" if hot.any()
                         else f" | hint all-cold  fp@0.5 {float(m05[cold].mean()):.3f}")
            print(line)

            # sheet row: albedo, hint, predicted metalness at 0.5, at hint 1
            tiles = [label(im0.copy(), f"{p.name} {im0.size[0]}x{im0.size[1]}")]
            if mask is not None:
                tiles.append(label(gray(mask), "HINT (operator)"))
            tiles.append(label(gray(m05), "metal @0.5 (default)"))
            tiles.append(label(gray(m10), "metal @hint1"))
            rows.append(tiles)

        th = 220
        scaled = []
        for r in rows:
            s = []
            for t in r:
                k = th / max(1, t.height - 18)
                s.append(t.resize((max(1, round(t.width * k)), th), Image.NEAREST))
            scaled.append(s)
        cw = max(t.width for r in scaled for t in r)
        sheet = Image.new("RGB", (4 * cw, len(scaled) * th), (12, 12, 12))
        for y, r in enumerate(scaled):
            for x, t in enumerate(r):
                sheet.paste(t, (x * cw, y * th))
        path = OUT / f"pred_{folder}.png"
        sheet.save(path)
        print(f"  wrote {path} ({sheet.width}x{sheet.height})")


if __name__ == "__main__":
    main()
