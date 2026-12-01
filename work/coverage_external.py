"""Would more texture files help on the copyrighted_nocommit items? Evaluate-only coverage analysis.

Nothing here trains anything and nothing is written outside runs/. The external images are only read to
compute features and predictions; no imagery is copied into the repository.

Per external image:
  * the 54-number whole-image fingerprint, the same quantity the model's gate reads
  * two nearest-neighbour distances into the 384-material library: fingerprint distance (z-scored over the
    library) and coarse-appearance distance (8x8 RGB thumbnail, the "does the library contain a texture
    that looks like this" question rather than "does it contain one with similar statistics")
  * the model's metalness level at hint 0.5, and for the masked items the error against the operator's mask
  * the nearest library material's own metalness mean, so the question "is the model just reporting the
    nearest library member's level" can be tested directly

Usage: python work/coverage_external.py r51_1b [more tags]
"""
import json
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "work"))
from pbrnet import data as DT  # noqa: E402
from pbrnet import infer as INF  # noqa: E402
from pbrnet import runs as RUN  # noqa: E402

BASE = ROOT / "copyrighted_nocommit"


def to_rgb(im):
    if im.mode in ("RGBA", "LA", "P"):
        im = im.convert("RGBA")
        bg = Image.new("RGBA", im.size, (40, 40, 40, 255))
        return Image.alpha_composite(bg, im).convert("RGB")
    return im.convert("RGB")


def feat(img, mode="circular"):
    """54-stat fingerprint plus an 8x8 RGB thumbnail, for an arbitrary RGB PIL image."""
    x = torch.from_numpy(np.asarray(img, dtype=np.uint8).astype(np.float32) / 255.0).permute(2, 0, 1)
    fp = INF._stats(x, mode).numpy().astype(np.float64)
    t = torch.nn.functional.adaptive_avg_pool2d(x[None], 8)[0].numpy().reshape(-1).astype(np.float64)
    return fp, t


def main():
    tags = sys.argv[1:] or ["r51_1b"]
    torch.set_num_threads(6)
    sets = DT.load_sets()
    names = [e["set"] for e in sets]
    print("library: computing fingerprints and thumbnails", flush=True)
    lib_fp, lib_th = [], []
    for e in sets:
        alb, *_ = DT.load_arrays(e)
        im = Image.fromarray(alb)
        a, b = feat(im)
        lib_fp.append(a)
        lib_th.append(b)
    lib_fp = np.stack(lib_fp)
    lib_th = np.stack(lib_th)
    fpm, fps = lib_fp.mean(0), lib_fp.std(0) + 1e-9
    thm, ths = lib_th.mean(0), lib_th.std(0) + 1e-9
    Zf, Zt = (lib_fp - fpm) / fps, (lib_th - thm) / ths
    d2f = ((Zf[:, None] - Zf[None]) ** 2).sum(-1)
    d2t = ((Zt[:, None] - Zt[None]) ** 2).sum(-1)
    np.fill_diagonal(d2f, np.inf)
    np.fill_diagonal(d2t, np.inf)
    lib_nn_f, lib_nn_t = np.sqrt(d2f.min(1)), np.sqrt(d2t.min(1))
    print(f"  library nearest-neighbour distance: fingerprint {lib_nn_f.mean():.2f} "
          f"(p90 {np.percentile(lib_nn_f, 90):.2f}), appearance {lib_nn_t.mean():.2f} "
          f"(p90 {np.percentile(lib_nn_t, 90):.2f})")

    # each library material's own metalness mean, from the pool targets
    tgt = np.load(ROOT / "data" / "baseline_pool" / "tgt.npy", mmap_mode="r")
    setidx = np.load(ROOT / "data" / "baseline_pool" / "set.npy")
    sums = np.zeros(len(names))
    cnt = np.zeros(len(names))
    for s0 in range(0, len(setidx), 65536):
        si = setidx[s0:s0 + 65536]
        np.add.at(sums, si, np.asarray(tgt[s0:s0 + 65536, 2], dtype=np.float64))
        np.add.at(cnt, si, 1.0)
    lib_metal = sums / np.maximum(cnt, 1)

    out = {}
    for tag in tags:
        model, cfg = RUN.load_run(tag, which="best")
        model.eval()
        print(f"\n=== {tag} ({cfg['model']})")
        rows = []
        for folder in ("test_nometal", "test_yesmetal"):
            d = BASE / folder
            files = sorted(p for p in d.iterdir() if p.is_file() and "_XX_metalhint" not in p.name)
            for p in files:
                im = to_rgb(Image.open(p))
                fp, th = feat(im)
                zf, zt = (fp - fpm) / fps, (th - thm) / ths
                df = np.sqrt(((Zf - zf) ** 2).sum(1))
                dt = np.sqrt(((Zt - zt) ** 2).sum(1))
                near_f, near_t = int(df.argmin()), int(dt.argmin())
                x = torch.from_numpy(np.asarray(im, dtype=np.uint8).astype(np.float32) / 255.0
                                     ).permute(2, 0, 1)
                m05 = INF.full_map(model, x, mode="circular", tile=1024, hint=0.5)[2].numpy()
                row = dict(folder=folder, name=p.name, mean05=float(m05.mean()),
                           frac05=float((m05 > 0.5).mean()), df=float(df.min()), dt=float(dt.min()),
                           near_f=names[near_f], near_t=names[near_t],
                           near_f_metal=float(lib_metal[near_f]), near_t_metal=float(lib_metal[near_t]))
                hp = [q for q in d.iterdir() if q.name.startswith(p.stem + "_XX_metalhint")]
                if hp:
                    mask = np.asarray(Image.open(hp[0]).convert("L").resize(im.size, Image.NEAREST),
                                      dtype=np.float32) / 255.0
                    m10 = INF.full_map(model, x, mode="circular", tile=1024, hint=1.0)[2].numpy()
                    hot, cold = mask > 0.5, mask <= 0.5
                    row["mae10"] = float(np.abs(m10 - mask).mean())
                    row["rec10"] = float(m10[hot].mean()) if hot.any() else float("nan")
                    row["fp10"] = float(m10[cold].mean()) if cold.any() else float("nan")
                    row["mask_mean"] = float(mask.mean())
                rows.append(row)
        out[tag] = rows
        nm = [r for r in rows if r["folder"] == "test_nometal"]
        ym = [r for r in rows if r["folder"] == "test_yesmetal"]
        print(f"  no-metal: {len(nm)} images, mean@0.5 {np.mean([r['mean05'] for r in nm]):.3f}")
        print(f"  real-metal: {len(ym)} images, mean@0.5 {np.mean([r['mean05'] for r in ym]):.3f}, "
              f"mae@hint1 {np.nanmean([r.get('mae10', np.nan) for r in ym]):.3f}")
        for label, key, libnn in (("fingerprint", "df", lib_nn_f), ("appearance", "dt", lib_nn_t)):
            a = np.array([r[key] for r in rows])
            e = np.array([r["mean05"] for r in rows])
            print(f"  nearest-library distance ({label}): external mean {a.mean():.2f}, "
                  f"library's own mean {libnn.mean():.2f}, ratio {a.mean() / libnn.mean():.2f}; "
                  f"corr with metalness level {np.corrcoef(a, e)[0, 1]:+.3f}")
        # is the level just the nearest library material's level?
        p = np.array([r["mean05"] for r in rows])
        for key in ("near_f_metal", "near_t_metal"):
            n = np.array([r[key] for r in rows])
            print(f"  corr(predicted level, nearest library material's metalness mean, "
                  f"{key[5]}) = {np.corrcoef(p, n)[0, 1]:+.3f}")
        nm_m = np.array([r["mean05"] for r in nm])
        print(f"  no-metal predicted level: mean {nm_m.mean():.3f}, median {np.median(nm_m):.3f}, "
              f"max {nm_m.max():.3f}")
        worst = sorted(nm, key=lambda r: -r["mean05"])[:5]
        for r in worst:
            print(f"    worst no-metal: {r['name'][:34]:34s} level {r['mean05']:.3f}  "
                  f"fp-dist {r['df']:.2f}  app-dist {r['dt']:.2f}  nearest {r['near_t'][:26]}")

    (ROOT / "runs" / "coverage_external.json").write_text(json.dumps(out, indent=1))
    print("\nwrote runs/coverage_external.json")


if __name__ == "__main__":
    main()
