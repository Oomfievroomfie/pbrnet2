"""The gate is a fingerprint lookup. Test that directly, and look at what it does on game textures.

`gate(x)` reads only the 54 whole-texture statistics (plus the hint and the nine numbers derived from
those statistics), never a pixel, so it can be evaluated from the statistics alone - no image pass. That
makes two cheap questions exact:

  1. for each game texture, which training material is its nearest neighbour in the (z-scored) 54-d
     fingerprint space, and does the gate answer the neighbour's answer?
  2. the same for a 2x upscale of the same texture, i.e. how much of the answer is "which material does
     this fingerprint look like" rather than "what is in the picture".

Also renders a few outputs so the shape of the failure can be looked at rather than inferred.
"""
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "work"))
from build_stats import stats_from_image  # noqa: E402
from pbrnet import data as DT  # noqa: E402
from pbrnet import infer as INF  # noqa: E402
from pbrnet import runs as RUN  # noqa: E402

EXT = ROOT / "copyrighted_nocommit"
LOOK = ROOT / "look" / "newtest"
LOOK.mkdir(parents=True, exist_ok=True)
TAG = sys.argv[1] if len(sys.argv) > 1 else "r33_stat9hint2"


def to_rgb(im):
    if im.mode in ("RGBA", "LA", "P"):
        im = im.convert("RGBA")
        bg = Image.new("RGBA", im.size, (40, 40, 40, 255))
        return Image.alpha_composite(bg, im).convert("RGB")
    return im.convert("RGB")


def stats_of(im):
    a = np.asarray(im, dtype=np.uint8).astype(np.float32) / 255.0
    return stats_from_image(torch.from_numpy(a).permute(2, 0, 1)[None]).numpy()


def gate_of(model, stats54, hint=0.5):
    """The gate depends on the 54 statistics and the hint only - no pixels."""
    x = torch.zeros(1, 753)
    x[0, 0] = float(hint)
    x[0, 699:753] = torch.from_numpy(np.asarray(stats54, dtype=np.float32))
    with torch.no_grad():
        return float(model.gate(x)[0, 0])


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
    train = np.load(ROOT / "data" / "gstats.npy")
    mu, sd = train.mean(0), np.maximum(train.std(0), 1e-6)
    sets = DT.load_sets()
    tz = (train - mu) / sd
    tgates = np.array([gate_of(model, train[i]) for i in range(len(train))])
    tmetal = []
    for e in sets:
        _, _, _, m = DT.load_arrays(e)
        tmetal.append(float((m > 127).mean()))
    tmetal = np.array(tmetal)
    print(f"{TAG}: {cfg['model']}, {model.n_params:,} params")
    print(f"gate over the 384 training materials: open on {int((tgates > 0.9).sum())}, "
          f"closed on {int((tgates < 0.1).sum())}, between {int(((tgates >= 0.1) & (tgates <= 0.9)).sum())}")

    items = []
    for folder in ["test_nometal", "test_yesmetal"]:
        for p in sorted((EXT / folder).iterdir()):
            if "_XX_metalhint" in p.name or not p.is_file():
                continue
            items.append((folder, p))
    print(f"\n{'texture':36s} {'gate':>5s} {'nn':30s} {'nn gate':>7s} {'nn metal':>8s} "
          f"{'gate@2x':>7s} {'2x nn':30s}")
    agree = 0
    for folder, p in items:
        im = to_rgb(Image.open(p))
        s = stats_of(im)
        z = (s - mu) / sd
        d = np.sqrt(((tz - z) ** 2).mean(1))
        j = int(np.argmin(d))
        im2 = im.resize((im.width * 2, im.height * 2), Image.BILINEAR)
        g2 = gate_of(model, stats_of(im2))
        d2 = np.sqrt(((tz - (stats_of(im2) - mu) / sd) ** 2).mean(1))
        j2 = int(np.argmin(d2))
        g = gate_of(model, s)
        agree += int((g > 0.5) == (tgates[j] > 0.5))
        print(f"{p.name[:36]:36s} {g:5.2f} {sets[j]['set'][:30]:30s} {tgates[j]:7.2f} "
              f"{tmetal[j]:8.2f} {g2:7.2f} {sets[j2]['set'][:30]:30s}")
    print(f"\ngate agrees with its nearest neighbour on {agree}/{len(items)} textures")
    diffs_nn, diffs_2x = [], []
    for folder, p in items:
        im = to_rgb(Image.open(p))
        s = stats_of(im)
        z = (s - mu) / sd
        j = int(np.argmin(np.sqrt(((tz - z) ** 2).mean(1))))
        g = gate_of(model, s)
        diffs_nn.append(abs(g - tgates[j]))
        im2 = im.resize((im.width * 2, im.height * 2), Image.BILINEAR)
        diffs_2x.append(abs(g - gate_of(model, stats_of(im2))))
    print(f"mean |gate - gate(nearest neighbour)| = {np.mean(diffs_nn):.3f}")
    print(f"same texture at 2x: mean |gate - gate@2x| = {np.mean(diffs_2x):.3f}")

    # render a few, at 512, so the failure has a shape
    show = [("test_nometal", "TX_B_N_Dark Elf_M_H01.BMP"), ("test_nometal", "TX_Guar_Limb.png"),
            ("test_yesmetal", "TX_A_Steel_gauntlet.bmp"), ("test_yesmetal", "Tx_A_Steel_shield.bmp"),
            ("test_yesmetal", "TX_A_Templar_UL_greave.bmp")]
    rows = []
    for folder, name in show:
        im = to_rgb(Image.open(EXT / folder / name))
        k = 512 / max(im.size)
        im = im.resize((round(im.width * k), round(im.height * k)), Image.BILINEAR)
        x = torch.from_numpy(np.asarray(im, dtype=np.uint8).astype(np.float32) / 255.0).permute(2, 0, 1)
        with torch.no_grad():
            m05 = INF.full_map(model, x, mode="circular", tile=1024, hint=0.5)[2].numpy()
            m10 = INF.full_map(model, x, mode="circular", tile=1024, hint=1.0)[2].numpy()
        rows.append([label(im, f"{name[:26]} @512"),
                     label(gray(m05), f"metal @0.5  mean {m05.mean():.2f}"),
                     label(gray(m10), f"metal @hint1 mean {m10.mean():.2f}")])
    th = 240
    sc = [[t.resize((round(t.width * th / (t.height - 18)), th), Image.LANCZOS) for t in r] for r in rows]
    cw = max(t.width for r in sc for t in r)
    sheet = Image.new("RGB", (3 * cw, len(sc) * th), (12, 12, 12))
    for y, r in enumerate(sc):
        for x, t in enumerate(r):
            sheet.paste(t, (x * cw, y * th))
    path = LOOK / f"gate_shape_{TAG}.png"
    sheet.save(path)
    print("wrote", path)


if __name__ == "__main__":
    main()
