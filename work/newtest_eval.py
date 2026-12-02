"""Evaluate metalness on the game textures using the supplied reference maps.

Two questions, in the order that matters:
  * on the no-metal folder, does it invent metal anywhere (hint 0.5, the default)?
  * on the real-metal folder, does it find the metal structure, and does the control hint rescue it?
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "work"))
from pbrnet import infer as INF  # noqa: E402
from pbrnet import runs as RUN  # noqa: E402
from pbrnet import descriptor as D  # noqa: E402

BASE = ROOT / "copyrighted_nocommit"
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


@torch.no_grad()
def sample_predictions(model, image, count):
    """Evaluate exact native neighbourhoods at the same points for each checkpoint."""
    w, h = image.size
    flat = np.random.default_rng(0).choice(h * w, min(count, h * w), replace=False)
    ys, xs = np.divmod(flat, w)
    img = torch.from_numpy(np.asarray(image).copy()).permute(2, 0, 1).float().div_(255)
    mode = "circular"
    pyr = D.build_pyramid(D.extend_img(img[None], mode), mode)
    d = D.sample_exact(pyr, torch.from_numpy(ys), torch.from_numpy(xs), h, w, mode,
                       torch.full((len(flat),), 0.5))
    summary = INF.image_summary(model, img, mode)
    parts = [d]
    if getattr(model, "needs_colour", False):
        parts.append(D.colour_feats(d))
    if summary is not None:
        parts.append(summary.expand(len(d), -1))
    features = torch.cat(parts, dim=1)
    out = {}
    for hint in HINTS:
        features[:, :3] = hint
        out[hint] = model.predict(features)[:, 2].numpy()
    return out, flat


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("tag", nargs="?", default="r33_stat9hint2")
    parser.add_argument("--which", choices=("best", "last"), default="best")
    parser.add_argument("--samples", type=int, default=0,
                        help="score this many native pixels per image and skip contact sheets")
    args = parser.parse_args()
    if args.samples < 0:
        parser.error("--samples must be nonnegative")
    output = ROOT / "look" / "newtest" / Path(args.tag).name / args.which
    torch.set_num_threads(6)
    model, cfg = RUN.load_run(args.tag, args.which)
    model.eval()
    if not args.samples:
        output.mkdir(parents=True, exist_ok=True)
    print(f"{args.tag}/{args.which}: {cfg['model']}, {model.n_params:,} params")

    for folder in ["test_nometal", "test_yesmetal"]:
        d = BASE / folder
        files = sorted(p for p in d.iterdir() if p.is_file() and "_XX_metalhint" not in p.name)
        rows = []
        scores = []
        print(f"\n=== {folder} ({len(files)} images) ===")
        for p in files:
            references = [q for q in d.iterdir() if q.stem.casefold() == p.stem.casefold() + "_xx_metalhint"]
            if folder == "test_yesmetal" and len(references) != 1:
                raise ValueError(f"{p.name}: expected one reference map, got {len(references)}")
            truth = None
            if references:
                with Image.open(references[0]) as reference:
                    truth = np.asarray(reference.convert("L"), dtype=np.float32) / 255.0
            if args.samples:
                with Image.open(p) as source:
                    im0 = to_rgb(source)
                outs, sampled = sample_predictions(model, im0, args.samples)
            else:
                outs = {}
                sampled = None
                for hint in HINTS:
                    im0, y = run(model, p, hint)
                    outs[hint] = y[..., 2]
            m05, m10 = outs[0.5], outs[1.0]
            line = f"  {p.name:44s} {im0.size[0]:4d}x{im0.size[1]:<4d} metal@0.5 mean {m05.mean():.3f} " \
                   f"max {m05.max():.3f} frac>.5 {float((m05 > 0.5).mean()):.3f}"
            if truth is not None and truth.shape != (im0.height, im0.width):
                raise ValueError(f"{p.name}: reference shape {truth.shape} disagrees with {im0.size}")
            if truth is None:
                expected = np.zeros_like(m05)
            else:
                expected = truth if sampled is None else truth.ravel()[sampled]
            hot = expected > 0.5
            record = {"image": p.name}
            for hint, predicted in ((0.5, m05), (1.0, m10)):
                positive = predicted > 0.5
                metrics = {"mae": float(np.abs(predicted - expected).mean()),
                           "positive_area": float(positive.mean())}
                if hot.any():
                    metrics["iou"] = float((positive & hot).sum() / (positive | hot).sum())
                    metrics["recall"] = float(positive[hot].mean())
                record[str(hint)] = metrics
            scores.append(record)
            print(f"{line} | {json.dumps(record)}", flush=True)
            if args.samples:
                continue

            # sheet row: albedo, hint, predicted metalness at 0.5, at hint 1
            tiles = [label(im0.copy(), f"{p.name} {im0.size[0]}x{im0.size[1]}")]
            if truth is not None:
                tiles.append(label(gray(truth), "Reference metalness"))
            tiles.append(label(gray(m05), "metal @0.5 (default)"))
            tiles.append(label(gray(m10), "metal @hint1"))
            rows.append(tiles)

        aggregate = {}
        for hint in map(str, HINTS):
            values = [row[hint] for row in scores]
            aggregate[hint] = {key: float(np.mean([r[key] for r in values if key in r]))
                               for key in sorted({k for r in values for k in r})}
        print(f"  {folder} macro {json.dumps(aggregate)}", flush=True)
        if rows:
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
            path = output / f"pred_{folder}.png"
            sheet.save(path)
            print(f"  wrote {path} ({sheet.width}x{sheet.height})")


if __name__ == "__main__":
    main()
