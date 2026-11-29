"""Edge-aware refinement of the metalness field, plus region metrics.

GT metalness is piecewise constant, so the right output is a field that is flat inside regions and
sharp at albedo edges.  Two classical tools, no new parameters:

  * guided filter (He et al. 2010) with the albedo luminance as guide: an edge-aware local linear
    model of the probability field.  Flat where the guide is flat, edge-preserving where it is not.
  * guided *logit* filtering, which corrects the field before the sigmoid instead of after.

Metrics that match "is the metal region in the right place": metal-mask IoU and Dice at 0.5, and the
area of spurious metal on textures whose ground truth is zero.  Also per-pixel MAE/MSE.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image, ImageDraw, ImageFont

from pbrnet import data as DT
from pbrnet import infer as INF
from pbrnet import runs as RUN

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "look"


def font(size=22):
    try:
        return ImageFont.load_default(size=size)
    except Exception:
        return ImageFont.load_default()


def to_u8(a):
    return (np.clip(a, 0.0, 1.0) * 255.0 + 0.5).astype(np.uint8)


def box(x, r, mode):
    k = 2 * r + 1
    return F.avg_pool2d(F.pad(x, (r, r, r, r), mode=mode), k, 1)


def guided(guide, p, r, eps, mode):
    """guide, p: [1,1,H,W]. Local linear model p ~ a*guide + b, averaged over a box."""
    mI, mp = box(guide, r, mode), box(p, r, mode)
    cIp, cII = box(guide * p, r, mode), box(guide * guide, r, mode)
    varI = (cII - mI * mI).clamp_min(1e-8)
    a = (cIp - mI * mp) / (varI + eps)
    b = mp - a * mI
    return box(a, r, mode) * guide + box(b, r, mode)


def logit(p):
    p = p.clamp(1e-6, 1 - 1e-6)
    return torch.log(p) - torch.log(1 - p)


@torch.no_grad()
def refine(model, img, r=6, eps=2e-3, mode="circular", use_logit=True):
    """Full map, then a guided-filter refine of the metalness channel only."""
    y = INF.full_map(model, img, mode=mode)
    H, W = img.shape[-2:]
    lum = (img * torch.tensor([0.2126, 0.7152, 0.0722]).view(3, 1, 1)).sum(0, keepdim=True)[None]
    m = y[2:3][None]
    if use_logit:
        out = torch.sigmoid(guided(lum, logit(m), r, eps, mode))
    else:
        out = guided(lum, m, r, eps, mode).clamp(0, 1)
    y2 = y.clone()
    y2[2] = out[0, 0]
    return y, y2


def iou(pred, gt, thr=0.5):
    p, g = pred > thr, gt > 0.5
    tp = float((p & g).sum())
    fp = float((p & ~g).sum())
    fn = float((~p & g).sum())
    if g.sum() == 0:
        return None, float(p.sum()) / p.numel()
    return tp / max(tp + fp + fn, 1), float(p.sum()) / p.numel()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tags", nargs="+", required=True)
    ap.add_argument("--textures", nargs="+", required=True)
    ap.add_argument("--r", type=int, default=6)
    ap.add_argument("--eps", type=float, default=2e-3)
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    torch.set_num_threads(6)
    sets = {s["set"]: s for s in DT.load_sets()}
    res = {}
    for tag in a.tags:
        model, cfg = RUN.load_run(tag)
        print(f"== {tag}  (r={a.r}, eps={a.eps})")
        print(f"{'texture':26s}{'MAE raw':>9s}{'MAE ref':>9s}{'MSE raw':>10s}{'MSE ref':>10s}{'IoU raw':>9s}{'IoU ref':>9s}{'metal%raw':>10s}{'metal%ref':>10s}")
        res[tag] = {}
        for tex in a.textures:
            e = sets[tex]
            alb, rough, ao, metal = DT.load_arrays(e)
            img = torch.from_numpy(alb.astype(np.float32) / 255.0).permute(2, 0, 1)
            gt = metal.astype(np.float32) / 255.0
            raw, ref = refine(model, img, a.r, a.eps)
            pr, pf = raw[2].numpy(), ref[2].numpy()
            i0, f0 = iou(torch.from_numpy(pr), torch.from_numpy(gt))
            i1, f1 = iou(torch.from_numpy(pf), torch.from_numpy(gt))
            d0, d1 = pr - gt, pf - gt
            res[tag][tex] = dict(
                mae_raw=float(np.abs(d0).mean()), mae_ref=float(np.abs(d1).mean()),
                mse_raw=float((d0 ** 2).mean()), mse_ref=float((d1 ** 2).mean()),
                iou_raw=i0, iou_ref=i1, metal_frac_raw=f0, metal_frac_ref=f1,
            )
            print(
                f"{tex:26s}{np.abs(d0).mean():9.4f}{np.abs(d1).mean():9.4f}"
                f"{(d0**2).mean():10.5f}{(d1**2).mean():10.5f}"
                f"{('%.3f' % i0) if i0 is not None else '   -':>9s}{('%.3f' % i1) if i1 is not None else '   -':>9s}"
                f"{f0*100:10.1f}{f1*100:10.1f}"
            )
            # side-by-side sheet: GT | raw | refined
            panes = [("GT metalness", gt), (f"{tag} raw", pr), (f"{tag} +guided r{a.r}", pf)]
            tiles = []
            for name, arr in panes:
                im = Image.fromarray(to_u8(arr), "L").convert("RGB").resize((512, 512), Image.LANCZOS)
                d = ImageDraw.Draw(im)
                d.rectangle([0, 0, 512, 26], fill=(0, 0, 0))
                d.text((5, 3), name, fill=(255, 255, 255), font=font())
                tiles.append(im)
            sheet = Image.new("RGB", (512 * len(tiles), 512), (25, 25, 25))
            for i, t in enumerate(tiles):
                sheet.paste(t, (i * 512, 0))
            stem = tex.replace("#", "_").replace(" ", "_")
            sheet.save(OUT / f"{stem}_metalness_refine.png")
    out = Path(a.out) if a.out else ROOT / "runs" / "refine_metrics.json"
    old = json.loads(out.read_text()) if out.exists() else {}
    old.update(res)
    out.write_text(json.dumps(old, indent=1))
    print("wrote", out)


if __name__ == "__main__":
    main()
