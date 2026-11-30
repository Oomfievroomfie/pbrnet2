"""External test set: run a checkpoint on copyrighted_nocommit/ and score it against the operator's masks.

Nothing here is training data - these are hand-painted game textures with the human's own metalness
masks, so unlike every other number in this study this is a test set the model has never been fitted to.

Reported per image:
  no-metal folder    mean@0.5, frac>0.5 (invented metal at the default hint)
  real-metal folder  IoU@0.5 against the operator mask, recall@hint1, fp@hint1 (the trunk alone, gate
                     forced open), and the MAE against the mask at hint 1

Usage: python work/external_eval.py <tag> [checkpoint: best|last] [sizes: native,1024]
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


def to_rgb(im):
    if im.mode in ("RGBA", "LA", "P"):
        im = im.convert("RGBA")
        bg = Image.new("RGBA", im.size, (40, 40, 40, 255))
        return Image.alpha_composite(bg, im).convert("RGB")
    return im.convert("RGB")


def resize(im, size):
    if size is None:
        return im
    k = size / max(im.size)
    return im if k <= 1 else im.resize((round(im.width * k), round(im.height * k)), Image.BILINEAR)


@torch.no_grad()
def metal(model, im, hint):
    x = torch.from_numpy(np.asarray(im, dtype=np.uint8).astype(np.float32) / 255.0).permute(2, 0, 1)
    return INF.full_map(model, x, mode="circular", tile=1024, hint=hint)[2].numpy()


def load_model(tag, ckpt):
    model, cfg = RUN.load_run(tag, which=ckpt or "best")
    model.eval()
    return model, cfg


def font(size=13):
    try:
        return ImageFont.load_default(size=size)
    except Exception:
        return ImageFont.load_default()


def label(img, text, height=18):
    strip = Image.new("RGB", (img.width, height), (18, 18, 18))
    ImageDraw.Draw(strip).text((4, 2), text, fill=(240, 240, 240), font=font())
    out = Image.new("RGB", (img.width, img.height + height), (18, 18, 18))
    out.paste(strip, (0, 0))
    out.paste(img, (0, height))
    return out


def gray(a):
    return Image.fromarray((np.clip(a, 0, 1) * 255.0 + 0.5).astype(np.uint8), "L").convert("RGB")


def main():
    tag = sys.argv[1] if len(sys.argv) > 1 else "r33_stat9hint2"
    ckpt = sys.argv[2] if len(sys.argv) > 2 else None
    sizes = [None, 1024]
    if len(sys.argv) > 3:
        sizes = [None if s == "native" else int(s) for s in sys.argv[3].split(",")]
    torch.set_num_threads(6)
    model, cfg = load_model(tag, ckpt)
    print(f"{tag}{'/' + ckpt if ckpt else ''}: {cfg['model']}, {model.n_params:,} params")

    lines = []
    sheets = {}
    for folder in ["test_nometal", "test_yesmetal"]:
        d = BASE / folder
        files = sorted(p for p in d.iterdir() if p.is_file() and "_XX_metalhint" not in p.name)
        print(f"\n=== {folder} ===")
        head = (f"  {'image':36s} {'size':>9s}  {'mean@.5':>7s} {'frac>.5':>7s}")
        if folder == "test_yesmetal":
            head += f" {'IoU@.5':>6s} {'rec@h1':>6s} {'fp@h1':>6s} {'mae@h1':>6s}"
        print(head)
        lines.append(f"=== {folder}")
        rows = []
        agg = []
        for p in files:
            hp = [q for q in d.iterdir() if q.name.startswith(p.stem + "_XX_metalhint")]
            hint_im = Image.open(hp[0]).convert("L") if hp else None
            base = to_rgb(Image.open(p))
            for size in sizes:
                im = resize(base, size)
                m05 = metal(model, im, 0.5)
                line = (f"  {p.name[:36]:36s} {im.width:4d}x{im.height:<4d}  "
                        f"{m05.mean():7.3f} {float((m05 > 0.5).mean()):7.3f}")
                if hint_im is not None:
                    mask = np.asarray(hint_im.resize(im.size, Image.NEAREST), dtype=np.float32) / 255.0
                    hot, cold = mask > 0.5, mask <= 0.5
                    m10 = metal(model, im, 1.0)
                    iou = ((m05 > 0.5) & hot).sum() / max(1, ((m05 > 0.5) | hot).sum())
                    rec = float(m10[hot].mean()) if hot.any() else float("nan")
                    fp = float(m10[cold].mean()) if cold.any() else float("nan")
                    line += f" {iou:6.2f} {rec:6.2f} {fp:6.2f} {float(np.abs(m10 - mask).mean()):6.3f}"
                    if size in (None, 1024):
                        rows.append([label(im.copy(), f"{p.name[:24]} {im.width}x{im.height}"),
                                     label(gray(mask), "HINT (operator)"),
                                     label(gray(m05), "metal @0.5"),
                                     label(gray(m10), "metal @hint1")])
                else:
                    if size in (None, 1024):
                        rows.append([label(im.copy(), f"{p.name[:24]} {im.width}x{im.height}"),
                                     label(gray(m05), "metal @0.5")])
                print(line)
                lines.append(line)
                agg.append(m05.mean())
        print(f"  {folder}: mean over images {np.mean(agg):.3f}")
        lines.append(f"  mean over images {np.mean(agg):.3f}")

        # contact sheet
        th = 200
        scaled = []
        for r in rows:
            s = []
            for t in r:
                k = th / max(1, t.height - 18)
                s.append(t.resize((max(1, round(t.width * k)), th), Image.LANCZOS))
            scaled.append(s)
        cw = max(t.width for r in scaled for t in r)
        ncol = max(len(r) for r in scaled)
        sheet = Image.new("RGB", (ncol * cw, len(scaled) * th), (12, 12, 12))
        for y, r in enumerate(scaled):
            for x, t in enumerate(r):
                sheet.paste(t, (x * cw, y * th))
        path = OUT / f"ext_{folder}_{tag}{'_' + ckpt if ckpt else ''}.png"
        sheet.save(path)
        print(f"  wrote {path}")
        sheets[folder] = path

    stem = f"{tag}{'_' + ckpt if ckpt else ''}"
    txt = OUT / f"external_{stem}.txt"
    txt.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("wrote", txt)


if __name__ == "__main__":
    main()
