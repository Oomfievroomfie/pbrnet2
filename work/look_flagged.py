"""Render the actual metalness map for the textures I have been arguing about, and look at them.

albedo | metalness at the default hint | pre-gate metalness (hint 1) | the gate's value, at 1:1 with a
nearest-upscale so single pixels are visible.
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

OUT = ROOT / "look" / "newtest"
EXT = ROOT / "copyrighted_nocommit"
TAG = sys.argv[1] if len(sys.argv) > 1 else "r43_ship"
NAMES = sys.argv[2].split(",") if len(sys.argv) > 2 else [
    "Tx_ex_stronghold_wall01.png", "Tx_BM_rock_snow_01a.png"]


def font(size=14):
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
    ImageDraw.Draw(strip).text((3, 2), text, fill=(240, 240, 240), font=font())
    out = Image.new("RGB", (img.width, img.height + height), (18, 18, 18))
    out.paste(strip, (0, 0))
    out.paste(img, (0, height))
    return out


def gray(a, stride=6):
    v = np.clip(a, 0, 1)
    if stride > 1:
        v = v.repeat(stride, 0).repeat(stride, 1)
    return Image.fromarray((v * 255.0 + 0.5).astype(np.uint8), "L").convert("RGB")


def main():
    torch.set_num_threads(6)
    model, cfg = RUN.load_run(TAG)
    model.eval()
    print(f"{TAG}: {cfg['model']}")
    rows = []
    for name in NAMES:
        folder = "test_yesmetal" if (EXT / "test_yesmetal" / name).exists() else "test_nometal"
        im = to_rgb(Image.open(EXT / folder / name))
        x = torch.from_numpy(np.asarray(im, dtype=np.uint8).astype(np.float32) / 255.0).permute(2, 0, 1)
        with torch.no_grad():
            m05 = INF.full_map(model, x, mode="circular", tile=1024, hint=0.5)[2].numpy()
            m10 = INF.full_map(model, x, mode="circular", tile=1024, hint=1.0)[2].numpy()
            gate = float(model.gate(torch.cat([
                torch.zeros(1, 699),
                torch.from_numpy(np.asarray(
                    __import__("build_stats").stats_from_image(x[None]).reshape(1, 54), dtype=np.float32))
            ], 1))[0, 0])
        print(f"  {name}: {im.width}x{im.height}  metal@0.5 mean {m05.mean():.3f}  "
              f"min {m05.min():.3f} max {m05.max():.3f}  std {m05.std():.3f}  "
              f"pre-gate mean {m10.mean():.3f}  gate {gate:.3f}")
        print(f"      histogram of metal@0.5: "
              + " ".join(f"{lo:.1f}-{lo + 0.1:.1f}:{100 * float(((m05 >= lo) & (m05 < lo + 0.1)).mean()):4.1f}%"
                         for lo in np.arange(0, 1.0, 0.1)))
        rows.append([label(im.resize((im.width * 2, im.height * 2), Image.NEAREST), f"{name} albedo"),
                     label(gray(m05, 2), f"metal @0.5  mean {m05.mean():.2f}"),
                     label(gray(m10, 2), f"pre-gate (hint1)  mean {m10.mean():.2f}")])
    h = max(t.height for r in rows for t in r)
    w = sum(t.width for t in rows[0])
    sheet = Image.new("RGB", (w, h * len(rows)), (12, 12, 12))
    for y, r in enumerate(rows):
        xoff = 0
        for t in r:
            sheet.paste(t, (xoff, y * h + (h - t.height)))
            xoff += t.width
    path = OUT / f"look_{TAG}_{NAMES[0][:12]}.png"
    sheet.save(path)
    print("wrote", path, sheet.size)


if __name__ == "__main__":
    main()
