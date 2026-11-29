"""What do textxs look like?
Find the textures whose ground-truth metalness is zero and where a model outputs the most metal,
then render GT against prediction for the worst ones so they can be looked at.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont

from pbrnet import data as DT
from pbrnet import evaluate as EV
from pbrnet import runs as RUN

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "look"


def font(size=20):
    try:
        return ImageFont.load_default(size=size)
    except Exception:
        return ImageFont.load_default()


def to_u8(a):
    return (np.clip(a, 0.0, 1.0) * 255.0 + 0.5).astype(np.uint8)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", required=True)
    ap.add_argument("--top", type=int, default=8)
    ap.add_argument("--render", action="store_true")
    ap.add_argument("--tile", type=int, default=384)
    a = ap.parse_args()
    torch.set_num_threads(6)
    splits = DT.make_splits()
    pts = EV.points_for("hold", splits)
    model, cfg = RUN.load_run(a.tag)
    desc = EV._descriptors(pts, "circular", getattr(model, "needs_stats", False),
                          getattr(model, "needs_colour", False))
    desc = EV.with_stats_head(model, desc, pts)
    outs = []
    with torch.no_grad():
        for s in range(0, len(desc), 8192):
            outs.append(model.predict(torch.from_numpy(np.asarray(desc[s : s + 8192], dtype=np.float32))).numpy())
    pr = np.concatenate(outs, 0)
    tgt = np.concatenate([p["tgt"] for p in pts], 0)
    rows = np.concatenate([[p["entry"]["set"]] * len(p["tgt"]) for p in pts])

    stats = []
    for n in dict.fromkeys(rows.tolist()):
        m = rows == n
        g = tgt[m, 2]
        if g.mean() > 0.01:          # only textures that really have no metal
            continue
        p = np.clip(pr[m, 2], 0, 1)
        stats.append(dict(set=n, gt=float(g.mean()), pred_mean=float(p.mean()),
                          metal_area=float((p > 0.5).mean()), mse=float(((p - g) ** 2).mean())))
    stats.sort(key=lambda d: -d["metal_area"])
    print(f"textures with GT metalness ~0: {len(stats)}")
    print(f"{'texture':28s}{'GT':>7s}{'pred':>7s}{'area>0.5':>10s}{'MSE':>9s}")
    for d in stats[: a.top]:
        print(f"{d['set']:28s}{d['gt']:7.3f}{d['pred_mean']:7.3f}{d['metal_area']*100:9.1f}%{d['mse']:9.5f}")
    print(f"median metal area over all zero-GT textures: "
          f"{100*np.median([d['metal_area'] for d in stats]):.2f}%")
    (ROOT / "runs" / f"false_metal_{a.tag}.json").write_text(json.dumps(stats, indent=1))

    if not a.render:
        return
    sets = {s["set"]: s for s in DT.load_sets()}
    from pbrnet import infer as INF

    picks = [d["set"] for d in stats[: a.top]]
    per_sheet = 4
    for k in range(0, len(picks), per_sheet):
        group = picks[k : k + per_sheet]
        tiles = []
        for tex in group:
            e = sets[tex]
            alb, rough, ao, metal = DT.load_arrays(e)
            img = torch.from_numpy(alb.astype(np.float32) / 255.0).permute(2, 0, 1)
            y = INF.full_map(model, img, mode="circular")[2].numpy()
            gt = metal.astype(np.float32) / 255.0
            for name, arr in ((f"GT {tex}", gt), (f"{a.tag} {tex}", y)):
                im = Image.fromarray(to_u8(arr), "L").convert("RGB").resize((a.tile, a.tile), Image.LANCZOS)
                d = ImageDraw.Draw(im)
                d.rectangle([0, 0, a.tile, 24], fill=(0, 0, 0))
                d.text((4, 3), name[:46], fill=(255, 255, 255), font=font())
                tiles.append(im)
        sheet = Image.new("RGB", (len(tiles) * a.tile, a.tile), (25, 25, 25))
        for i, t in enumerate(tiles):
            sheet.paste(t, (i * a.tile, 0))
        p = OUT / f"false_metal_{a.tag}_{k//per_sheet}.png"
        sheet.save(p)
        print("wrote", p, sheet.size)


if __name__ == "__main__":
    main()
