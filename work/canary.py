"""Read the memorisation canary: AM_BP1 and AM_BP3, both channels, own and swapped fingerprint.

The primary reading is `work/canary_background.py`: the predicted background level of each image
against its own target, in the black-void region where the albedo is identical black in both and only
identity can supply the level. The swaps here decompose where a difference comes from once one exists;
a large swap response on its own is not evidence of memorisation (REPORT.md 8.33, 8.27).

The pair is built as a canary. The albedos are the same breastplate at two contrasts with black void
backgrounds in all four corners, i.e. almost no pixel evidence to tell them apart. The targets cross:

    AM_BP1: AO background BRIGHT (0.728), roughness background DARK   (0.600)
    AM_BP3: AO background DARK   (0.323), roughness background BRIGHT (0.928)

A model that memorises reproduces the crossing per image. A model that generalises must give both images
the same answer, because the inputs differ almost not at all. So the canary is not "is the AO background
right" but "do the two images get opposite backgrounds in both channels, and does the answer follow the
image or the pixels".

Three reads per checkpoint:
  own      each image with its own 54-number fingerprint     -> does it reproduce the crossing?
  swapped  each image with the other's fingerprint           -> is the level coming from the fingerprint?
  truth    the target backgrounds, for the sign comparison.

Background = the albedo's black void (luma < 0.05) and, separately, 48 px at each of the four corners.

Usage: python work/canary.py <tag> [<tag> ...]
"""
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "work"))
import memo_diag as MD  # noqa: E402
from pbrnet import data as DT  # noqa: E402
from pbrnet import runs as RUN  # noqa: E402
from pbrnet import statpredict as SP  # noqa: E402

CH = (1, 0)          # AO, roughness (targets are r/a/m in that order)
NAMES = {1: "AO", 0: "rough"}
C = 48               # corner window


def corner_mask(h, w, c=C):
    m = np.zeros((h, w), bool)
    m[:c, :c] = m[:c, -c:] = m[-c:, :c] = m[-c:, -c:] = True
    return m


def load(name):
    sets = {e["set"]: e for e in DT.load_sets()}
    alb, rough, ao, metal = DT.load_arrays(sets[name])
    h, w = ao.shape
    tgt = np.stack([rough, ao], 0).astype(np.float32) / 255.0   # [rough, ao]
    return alb, tgt, MD.bgmask(alb), corner_mask(h, w)


@torch.no_grad()
def predict_with_thumb(model, img, thumb_src, hint=0.5, mode="circular", rows=128):
    """Full map for a thumbnail model, with the summary taken from `thumb_src` rather than from `img`.

    Same construction as `statpredict.predict_with_stats`, except the per-set block is the 192-value box
    thumbnail of `thumb_src` - so `thumb_src is img` is ordinary inference and `thumb_src` the other image
    of the pair is the swap.
    """
    from pbrnet import descriptor as D
    from pbrnet import infer as INF

    model.eval()
    h, w = img.shape[-2:]
    th = INF.image_summary(model, thumb_src, mode)
    pyr = D.build_pyramid(D.extend_img(img[None], mode), mode)
    out = torch.zeros(3, h, w)
    for y0 in range(0, h, rows):
        y1 = min(h, y0 + rows)
        ys = torch.arange(y0, y1).repeat_interleave(w)
        xs = torch.arange(0, w).repeat(y1 - y0)
        d = D.sample_exact(pyr, ys, xs, h, w, mode, torch.full((len(ys),), float(hint)))
        if getattr(model, "needs_colour", False):
            d = torch.cat([d, D.colour_feats(d)], 1)
        d = torch.cat([d, th.expand(len(ys), -1)], 1)
        out[:, y0:y1] = model.predict(d).reshape(y1 - y0, w, 3).permute(2, 0, 1)
    return out.numpy()


def main():
    tags = sys.argv[1:] or ["r52_cat"]
    a, b = MD.PAIR
    alb_a, tgt_a, bg_a, cn_a = load(a)
    alb_b, tgt_b, bg_b, cn_b = load(b)
    print(f"{a} vs {b}: measured on the pair itself")
    for ch in CH:
        print(f"  {NAMES[ch]:5s} GT background: {a} {tgt_a[ch][bg_a].mean():.3f}   "
              f"{b} {tgt_b[ch][bg_b].mean():.3f}   -> target gap "
              f"{tgt_a[ch][bg_a].mean() - tgt_b[ch][bg_b].mean():+.3f}")
        print(f"  {NAMES[ch]:5s} GT corners   : {a} {tgt_a[ch][cn_a].mean():.3f}   "
              f"{b} {tgt_b[ch][cn_b].mean():.3f}")

    for tag in tags:
        model, cfg = RUN.load_run(tag)
        imgs = {a: MD.as_img(alb_a), b: MD.as_img(alb_b)}
        fps = {n: MD.fp(imgs[n]) for n in (a, b)}
        use_thumb = bool(getattr(model, "thumb_dim", 0))
        print(f"\n{tag}  summary={'thumbnail' if use_thumb else 'statistics'} "
              f"exact={int(bool(cfg.get('exact_photo')))} seed={cfg.get('seed')} "
              f"init={cfg.get('init')}")
        pred = {}
        for pix in (a, b):
            for st in (a, b):
                if use_thumb:
                    # the summary is an 8x8 thumbnail of an image: "own" uses this image's, "swapped"
                    # uses the other's, with the pixels held fixed - the same intervention as the
                    # statistics swap, in the representation that replaced it
                    y = predict_with_thumb(model, imgs[pix], imgs[st])
                else:
                    y = SP.predict_with_stats(model, imgs[pix], MD.st_t(fps[st]), hint=0.5,
                                              mode="circular", rows=128).numpy()
                pred[(pix, st)] = y
        ok_sign = 0
        for ch in CH:
            row = []
            for pix in (a, b):
                own = pred[(pix, pix)][ch]
                swp = pred[(pix, b if pix == a else a)][ch]
                bgm = bg_a if pix == a else bg_b
                cnm = cn_a if pix == a else cn_b
                row.append((float(own[bgm].mean()), float(own[cnm].mean()),
                            float(swp[bgm].mean())))
            d_own = row[0][0] - row[1][0]
            d_gt = float(tgt_a[ch][bg_a].mean() - tgt_b[ch][bg_b].mean())
            ok_sign += int(np.sign(d_own) == np.sign(d_gt))
            print(f"  {NAMES[ch]:5s} own: {a} {row[0][0]:.3f} (corners {row[0][1]:.3f})   "
                  f"{b} {row[1][0]:.3f} (corners {row[1][1]:.3f})   own gap {d_own:+.3f} "
                  f"vs target {d_gt:+.3f}")
            print(f"  {NAMES[ch]:5s} swapped: {a} {row[0][2]:.3f}   {b} {row[1][2]:.3f}   "
                  f"swapped gap {row[0][2] - row[1][2]:+.3f}")
        print(f"  canary: own-background crossing reproduced in {ok_sign} of 2 channels")
    return 0


if __name__ == "__main__":
    sys.exit(main())
