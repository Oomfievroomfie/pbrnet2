"""Compare the shipping descriptor+gate model against the best block model on pure_holdout.

    work\\.venv\\Scripts\\python.exe work/compare_holdout.py [--sets axe,radio] [--models ship,block]

Reads every <set>_Color / _Roughness / _AmbientOcclusion / _Metalness in pure_holdout/,
predicts the full image with each model, reports per-channel MAE/MSE on the channels the
set actually provides, and writes a montage per set to runs/holdout_compare/.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import torch
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
import sys
sys.path.insert(0, str(ROOT / "work"))
from pbrnet import infer as INF, runs as RUN  # noqa: E402

CH = ("Roughness", "AmbientOcclusion", "Metalness")
CHN = ("rough", "ao", "metal")
BLOCK_RUN = ROOT / "experiments" / "block_unet" / "runs" / "block_steps25m"


def to_img(a):
    return (np.clip(a, 0, 1).transpose(1, 2, 0) * 255 + 0.5).astype(np.uint8)


def load_float(path, rgb=False):
    im = Image.open(path)
    if rgb:
        im = im.convert("RGB")
    elif im.mode in ("P", "L", "RGBA", "LA"):
        im = im.convert("L")
    else:
        im = im.convert("RGB")
    a = np.asarray(im, dtype=np.float32)
    if im.mode == "L":
        a = a[..., None]
    return a / 255.0


def discover(root):
    sets = {}
    for f in sorted(root.iterdir()):
        if not f.is_file():
            continue
        for c in ("Color",) + CH:
            suffix = f"_{c}."
            if suffix in f.name:
                base = f.name.split(suffix)[0]
                key = CHN[CH.index(c)] if c in CH else "color"
                sets.setdefault(base, {})[key] = f
                break
    return sets


def load_models(which):
    out = {}
    if "ship" in which:
        m, _ = RUN.load_run("r51_1b")
        m.eval()
        out["ship"] = m
    if "block" in which:
        c = json.loads((BLOCK_RUN / "config.json").read_text())
        m = RUN.build(c)
        m.load_state_dict(torch.load(BLOCK_RUN / "best.pt", map_location="cpu"))
        m.eval()
        out["block"] = m
    return out


@torch.no_grad()
def predict(model, img, hint):
    if getattr(model, "descriptor_model", False):
        return INF.full_map(model, img, mode="circular", tile=0, hint=hint)
    return INF.full_map(model, img, mode="circular", tile=512)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sets", default="")
    ap.add_argument("--hint", type=float, default=0.5, help="metalness hint given to the shipping model")
    ap.add_argument("--models", default="ship,block")
    a = ap.parse_args()
    which = a.models.split(",")
    sets = discover(ROOT / "pure_holdout")
    if a.sets:
        want = set(a.sets.split(","))
        sets = {k: v for k, v in sets.items() if k in want}
    models = load_models(which)
    outdir = ROOT / "look" / "holdout_compare"
    outdir.mkdir(parents=True, exist_ok=True)
    resdir = ROOT / "runs" / "holdout_compare"
    resdir.mkdir(parents=True, exist_ok=True)
    rows = []
    for name, files in sets.items():
        alb = torch.from_numpy(load_float(files["color"], rgb=True).transpose(2, 0, 1)).float()
        H, W = alb.shape[-2:]
        gt = torch.full((3, H, W), np.nan)
        for ci, key in enumerate(CHN):
            if key in files:
                t = load_float(files[key])
                if t.shape[-1] == 1:
                    t = t[..., 0]
                else:
                    t = t[..., 0]
                if t.shape[:2] != (H, W):
                    t = np.asarray(Image.fromarray((t * 255).astype(np.uint8)).resize(
                        (W, H), Image.BILINEAR), dtype=np.float32) / 255.0
                gt[ci] = torch.from_numpy(t)
        has = [ci for ci in range(3) if torch.isfinite(gt[ci]).all()]
        # the descriptor pyramid needs sizes it can tile; use a centred multiple-of-32 crop
        S = min(768, (min(H, W) // 256) * 256)
        y0, x0 = (H - S) // 2, (W - S) // 2
        alb = alb[..., y0:y0 + S, x0:x0 + S]
        gt = gt[..., y0:y0 + S, x0:x0 + S]
        H = W = S
        hint = float(a.hint)
        preds = {}
        for tag, m in models.items():
            try:
                preds[tag] = predict(m, alb, hint).clamp(0, 1)
            except Exception as exc:
                print(f"{name:22s} {tag} failed: {type(exc).__name__}: {str(exc)[:80]}", flush=True)
        if not preds:
            continue
        rec = dict(set=name, size=[W, H], hint=round(hint, 3), channels=[CHN[i] for i in has])
        lines = []
        for tag, p in preds.items():
            mae = [float((p[i] - gt[i]).abs().mean()) for i in has]
            mse = [float(((p[i] - gt[i]) ** 2).mean()) for i in has]
            rec[tag] = dict(mae=mae, mse=mse, mean_mse=float(np.mean(mse)))
        rows.append(rec)
        # montage: albedo | GT | ship | block (r,a,m per panel)
        panels = [to_img(alb.numpy())]
        gimg = gt.clone()
        for i in range(3):
            if i not in has:
                gimg[i] = 0.0
        panels.append(to_img(gimg.numpy()))
        for tag in ("ship", "block"):
            if tag in preds:
                panels.append(to_img(preds[tag].numpy()))
        sep = np.full((H, 6, 3), 128, np.uint8)
        row = panels[0]
        for p in panels[1:]:
            row = np.concatenate([row, sep, p], 1)
        Image.fromarray(row).save(outdir / f"{name.replace('#', '_')}.png")
        print(f"{name:22s} {W}x{H} hint {hint:.2f}  " + "  ".join(
            f"{t} MSE {rec[t]['mean_mse']:.4f}" for t in preds), flush=True)
    (resdir / "metrics.json").write_text(json.dumps(rows, indent=1))
    print("\nset                     " + "".join(f"{t:>16s}" for t in models))
    for r in rows:
        print(f"{r['set']:22s} " + "".join(
            f"{r[t]['mean_mse']:16.4f}" if t in r else f"{'-':>16s}" for t in models))
    for t in models:
        vals = [r[t]["mean_mse"] for r in rows if t in r]
        print(f"{t:>22s} mean over sets {np.mean(vals):.5f}  ({len(vals)} sets)")


if __name__ == "__main__":
    main()





