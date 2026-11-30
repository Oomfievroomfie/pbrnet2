"""Look at the metalness structure cases: albedo, truth metal, predicted metal, at 1:1."""
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "work"))
from pbrnet import data as DT  # noqa: E402
from pbrnet import infer as INF  # noqa: E402
from pbrnet import runs as RUN  # noqa: E402

OUT = ROOT / "look" / "newtest"
OUT.mkdir(parents=True, exist_ok=True)
TAG = sys.argv[1] if len(sys.argv) > 1 else "r33_stat9hint2"
NAMES = sys.argv[2].split(",") if len(sys.argv) > 2 else [
    "AA2_helmet", "AA3_kn3", "AHM_Lantern_01_brass", "AA_ring0", "AA3_suit2", "AA3_chest",
    "Chainmail003#1K", "AA2_dagger2",
]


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
    torch.set_num_threads(6)
    model, cfg = RUN.load_run(TAG)
    model.eval()
    sets = {e["set"]: e for e in DT.load_sets()}
    rows = []
    for name in NAMES:
        e = sets[name]
        alb, rough, ao, metal = DT.load_arrays(e)
        H, W = metal.shape
        s = min(320, H, W)
        y0, x0 = (H - s) // 2, (W - s) // 2
        sub = np.s_[y0:y0 + s, x0:x0 + s]
        img = torch.from_numpy(alb[sub].astype(np.float32) / 255.0).permute(2, 0, 1)
        with torch.no_grad():
            y = INF.full_map(model, img, mode="circular", tile=512, hint=0.5).permute(1, 2, 0).numpy()
            y1 = INF.full_map(model, img, mode="circular", tile=512, hint=1.0)[2].numpy()
        gtm = metal[sub].astype(np.float32) / 255.0
        gtr = rough[sub].astype(np.float32) / 255.0
        print(f"{name}: {W}x{H} crop {s}  truth metal mean {gtm.mean():.3f}  "
              f"pred {y[..., 2].mean():.3f}  pred@hint1 {y1.mean():.3f}")
        rows.append([
            label(Image.fromarray(alb[sub]).resize((s, s), Image.NEAREST), f"{name} albedo"),
            label(gray(gtm), "TRUTH metal"),
            label(gray(y[..., 2]), "pred metal @0.5"),
            label(gray(y1), "pred metal @hint1"),
            label(gray(gtr), "truth roughness"),
            label(gray(y[..., 0]), "pred roughness"),
        ])
    th = 260
    scaled = []
    for r in rows:
        scaled.append([t.resize((round(t.width * th / (t.height - 18)), th), Image.LANCZOS) for t in r])
    cw = max(t.width for r in scaled for t in r)
    sheet = Image.new("RGB", (6 * cw, len(scaled) * th), (12, 12, 12))
    for yy, r in enumerate(scaled):
        for xx, t in enumerate(r):
            sheet.paste(t, (xx * cw, yy * th))
    path = OUT / f"structure_{TAG}.png"
    sheet.save(path)
    print("wrote", path, sheet.size)


if __name__ == "__main__":
    main()
