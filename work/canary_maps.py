"""The canary, measured the way it has to be measured: maps, per image, per channel, side by side.

The pair is ill-posed on purpose - near-identical albedos, crossing targets - so no pooled MSE/MAE can rank
two network configurations on it: memorising the pair *improves* every aggregate number, and generalising
worsens it. What distinguishes configurations is whether the two images come out **different** or **the
same**, and where: a memorising model reproduces each image's own crossing, a generalising one gives both
the same field, and a partially memorising one does something in between that only shows up in the map.

For each checkpoint this writes, per channel (roughness, AO, metalness):

    look/canary_<ch>_<tag>.png      GT1 | pred1 | GT2 | pred2, whole image, one row per checkpoint
    look/canary_<ch>_zoom_<tag>.png the inside-edge crop at 1:1, nearest-upscaled, where a memorising
                                    model grows BP3's dark AO trim / roughness halo on BP1

Usage: python work/canary_maps.py <tag> [<tag> ...]
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "work"))
import memo_diag as MD  # noqa: E402
from pbrnet import data as DT  # noqa: E402
from pbrnet import infer as INF  # noqa: E402
from pbrnet import runs as RUN  # noqa: E402
from pbrnet import statpredict as SP  # noqa: E402

PAIR = ("AM_BP1", "AM_BP3")
CH = {0: "rough", 1: "ao", 2: "metal"}
OUT = ROOT / "look"
# 1:1 crop of the inside of the armour edge on the upper left plate, where the trim/halo appears
CROP = (140, 120, 160)


def load(name):
    sets = {e["set"]: e for e in DT.load_sets()}
    alb, rough, ao, metal = DT.load_arrays(sets[name])
    tgt = np.stack([rough, ao, metal], 0).astype(np.float32) / 255.0
    return alb, tgt


def to_u8(a):
    return np.clip(a * 255.0, 0, 255).astype(np.uint8)


def band(images, labels=None, sep=6, dark=40):
    h = max(i.shape[0] for i in images)
    w = sum(i.shape[1] for i in images) + sep * (len(images) - 1)
    out = np.full((h, w), dark, np.uint8)
    x = 0
    for i in images:
        out[:i.shape[0], x:x + i.shape[1]] = i
        x += i.shape[1] + sep
    return out


def vstack(bands, sep=6, dark=40):
    w = max(b.shape[1] for b in bands)
    h = sum(b.shape[0] for b in bands) + sep * (len(bands) - 1)
    out = np.full((h, w), dark, np.uint8)
    y = 0
    for b in bands:
        out[y:y + b.shape[0], :b.shape[1]] = b
        y += b.shape[0] + sep
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("tags", nargs="*", default=["r52_cat"], help="run tags, with optional @checkpoint")
    parser.add_argument("--out", type=Path, default=OUT)
    args = parser.parse_args()
    tags = args.tags
    args.out.mkdir(parents=True, exist_ok=True)
    albs, tgts = {}, {}
    for n in PAIR:
        albs[n], tgts[n] = load(n)
    y0, x0, s = CROP
    preds = {}
    for label in tags:
        tag, _, which = label.partition("@")
        model, cfg = RUN.load_run(tag, which or "best")
        use_thumb = bool(getattr(model, "thumb_dim", 0))
        for n in PAIR:
            img = MD.as_img(albs[n])
            if use_thumb:
                # the summary is a thumbnail of the image being predicted: computed here, per image,
                # exactly as at any other inference time
                y = INF.full_map(model, img, mode="circular", hint=0.5)
            else:
                st = MD.fp(img)
                y = SP.predict_with_stats(model, img, MD.st_t(st), hint=0.5, mode="circular",
                                          rows=128)
            preds[(label, n)] = y.detach().numpy() if hasattr(y, "detach") else y
        print(f"{label}: predicted both images (model {cfg.get('model')}, "
              f"summary={'thumbnail' if use_thumb else 'statistics'}, "
              f"exact_photo={int(bool(cfg.get('exact_photo')))}, seed={cfg.get('seed')})")

    for ci, cname in CH.items():
        rows = []
        for tag in tags:
            imgs = []
            for n in PAIR:
                imgs.append(to_u8(tgts[n][ci]))
            for n in PAIR:
                imgs.append(to_u8(preds[(tag, n)][ci]))
            rows.append(band(imgs, []))
        sheet = vstack(rows)
        p = args.out / f"canary_{cname}_tags.png"
        Image.fromarray(sheet).save(p)
        print(f"wrote {p}   columns: GT {PAIR[0]} | GT {PAIR[1]} | pred {PAIR[0]} | pred {PAIR[1]}   "
              f"rows: {', '.join(tags)}")

        zrows = []
        for tag in tags:
            imgs = [to_u8(tgts[n][ci])[y0:y0 + s, x0:x0 + s] for n in PAIR]
            imgs += [to_u8(preds[(tag, n)][ci])[y0:y0 + s, x0:x0 + s] for n in PAIR]
            z = band(imgs)
            z = np.repeat(np.repeat(z, 2, 0), 2, 1)
            zrows.append(z)
        zsheet = vstack(zrows)
        pz = args.out / f"canary_{cname}_zoom.png"
        Image.fromarray(zsheet).save(pz)
        print(f"wrote {pz}   1:1 crop at ({y0},{x0}) {s}x{s}, 2x nearest")
    return 0


if __name__ == "__main__":
    sys.exit(main())
