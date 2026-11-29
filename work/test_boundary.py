"""Contract tests: exact resolution, native boundary handling, no seams, tiling.

Every candidate is tested identically.  What is checked, and why:

1. resolution / range / finiteness on odd, tiny and very asymmetric sizes, in both modes.
2. wrapping exactness: rolling the input by a full period of the network (its total stride)
   rolls the output exactly.  This is the operational meaning of "exactly wrapping".
3. non-wrapping locality: perturbing the input farther than the declared receptive radius
   away from a probe pixel must not change the probe.  This is what makes the halo used for
   tiling and for the boundary extension exact, and it is checked in both modes.
4. tiling: tiled inference must equal whole-image inference bit for bit.
5. seam control: on the (tileable) full texture, compare the output's wrap discontinuity with
   the ground truth's wrap discontinuity.  The GT maps of ambientCG sets contain real seams of
   their own, so the absolute number is meaningless -- the model must not add one.
6. border-band homogeneity: adjacent-pixel difference statistics in the outermost band versus
   the interior; a mishandled boundary shows up as a spike there.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from pbrnet import data as DT
from pbrnet import infer as INF
from pbrnet import models as M
from pbrnet import runs as RUN


def load_img(name):
    sets = {s["set"]: s for s in DT.load_sets()}
    alb, rough, ao, metal = DT.load_arrays(sets[name])
    img = torch.from_numpy(alb.astype(np.float32) / 255.0).permute(2, 0, 1)
    tgt = torch.from_numpy(np.stack([rough, ao, metal], -1).astype(np.float32) / 255.0).permute(2, 0, 1)
    return img, tgt


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=None)
    ap.add_argument("--ckpt", default=None)
    ap.add_argument("--run", default=None)
    ap.add_argument("--texture", default="PavingStones148#1K")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()

    torch.manual_seed(0)
    if a.run:
        model, cfg = RUN.load_run(a.run)
        name = cfg["model"]
    else:
        name = a.model
        model = M.build(a.model)
        if a.ckpt:
            model.load_state_dict(torch.load(a.ckpt))
    model.eval()
    period = 512 if getattr(model, "descriptor_model", False) else 16
    res = {"model": name, "source": a.ckpt or a.run, "params": model.n_params,
           "radius": model.radius, "period": period, "tests": {}}
    base, gt_all = load_img(a.texture)
    # tile the source so every test size (up to 2048) is actually available
    base = torch.tile(base, (1, 3, 4))[:, :3072, :3072].contiguous()
    gt_all = torch.tile(gt_all, (1, 3, 4))[:, :3072, :3072].contiguous()

    # 1 -------------------------------------------------------------------------
    shapes = [(1, 1), (3, 7), (37, 53), (255, 257), (511, 1023), (1023, 512), (1, 2048), (64, 64)]
    bad = []
    for h, w in shapes:
        sub = base[:, 7 : 7 + h, 11 : 11 + w].contiguous()
        for mode in ("circular", "replicate"):
            y = INF.full_map(model, sub, mode=mode)
            if tuple(y.shape) != (3, h, w):
                bad.append([h, w, mode, "shape", list(y.shape)])
            if not torch.isfinite(y).all():
                bad.append([h, w, mode, "non-finite"])
            if float(y.min()) < 0.0 or float(y.max()) > 1.0:
                bad.append([h, w, mode, "range", float(y.min()), float(y.max())])
    res["tests"]["resolution_and_range"] = {"shapes": len(shapes), "failures": bad}

    # 2 -------------------------------------------------------------------------
    sub = base[:, 3 : 3 + 576, 5 : 5 + 576].contiguous()
    y0 = INF.full_map(model, sub, mode="circular")
    rolls = []
    for dy, dx in [(period, period), (period, 0), (0, -period)]:
        s = INF.full_map(model, torch.roll(sub, (int(dy), int(dx)), (1, 2)), mode="circular")
        rolls.append([int(dy), int(dx), (torch.roll(s, (-int(dy), -int(dx)), (1, 2)) - y0).abs().max().item()])
    res["tests"]["wrap_equivariance_period_rolls"] = rolls
    res["tests"]["wrap_equivariance_period_ok"] = max(r[2] for r in rolls) < 2e-5
    small = []
    for dy, dx in [(1, 1), (3, 5), (7, 0)]:
        s = INF.full_map(model, torch.roll(sub, (dy, dx), (1, 2)), mode="circular")
        small.append([dy, dx, (torch.roll(s, (-dy, -dx), (1, 2)) - y0).abs().max().item()])
    res["tests"]["wrap_equivariance_1px_shifts"] = small

    # 3 -------------------------------------------------------------------------
    loc = {}
    probe = (288, 288)
    d = model.radius + 24
    for mode in ("circular", "replicate"):
        y_ref = INF.full_map(model, sub, mode=mode)
        pert = sub.clone()
        py, px = (probe[0] + d) % 576, (probe[1] + d) % 576
        pert[:, py, px] = 1.0 - pert[:, py, px]
        y_p = INF.full_map(model, pert, mode=mode)
        loc[mode] = (y_ref[:, probe[0], probe[1]] - y_p[:, probe[0], probe[1]]).abs().max().item()
    res["tests"]["locality_probe_maxabs"] = loc
    res["tests"]["locality_ok"] = max(loc.values()) < 2e-5

    # 4 -------------------------------------------------------------------------
    whole = INF.full_map(model, sub, mode="circular", tile=0)
    tiled = INF.full_map(model, sub, mode="circular", tile=192)
    dt_ = (whole - tiled).abs().max().item()
    res["tests"]["tile_vs_whole_maxabs"] = dt_
    res["tests"]["tile_vs_whole_ok"] = dt_ < 2e-5

    # 5 -------------------------------------------------------------------------
    H, W = 320, 320
    tile = base[:, :H, :W].contiguous()
    gtt = gt_all[:, :H, :W]
    seam = {}
    for mode in ("circular", "replicate"):
        y = INF.full_map(model, tile, mode=mode)
        d_h = (y[:, :-1] - y[:, 1:]).abs().mean(1)
        d_w = (y[:, :, :-1] - y[:, :, 1:]).abs().mean(1)
        seam[mode] = {
            "wrap_h": (y[:, -1] - y[:, 0]).abs().mean(1).mean().item(),
            "int_h": d_h[:, 8:-8].mean().item(),
            "wrap_w": (y[:, :, -1] - y[:, :, 0]).abs().mean(1).mean().item(),
            "int_w": d_w[:, 8:-8].mean().item(),
        }
        seam[mode]["ratio_h"] = seam[mode]["wrap_h"] / max(seam[mode]["int_h"], 1e-9)
        seam[mode]["ratio_w"] = seam[mode]["wrap_w"] / max(seam[mode]["int_w"], 1e-9)
    dgh = (gtt[:, :-1] - gtt[:, 1:]).abs().mean(1)
    dgw = (gtt[:, :, :-1] - gtt[:, :, 1:]).abs().mean(1)
    seam["gt"] = {
        "wrap_h": (gtt[:, -1] - gtt[:, 0]).abs().mean(1).mean().item(),
        "int_h": dgh[:, 8:-8].mean().item(),
        "wrap_w": (gtt[:, :, -1] - gtt[:, :, 0]).abs().mean(1).mean().item(),
        "int_w": dgw[:, 8:-8].mean().item(),
    }
    seam["gt"]["ratio_h"] = seam["gt"]["wrap_h"] / max(seam["gt"]["int_h"], 1e-9)
    seam["gt"]["ratio_w"] = seam["gt"]["wrap_w"] / max(seam["gt"]["int_w"], 1e-9)
    res["tests"]["seam"] = seam

    # 6 -------------------------------------------------------------------------
    band = {}
    for mode in ("circular", "replicate"):
        y = INF.full_map(model, tile, mode=mode)
        dh = (y[:, :-1] - y[:, 1:]).abs().mean(1)
        dw = (y[:, :, :-1] - y[:, :, 1:]).abs().mean(1)
        band[mode] = {
            "row_edge_vs_interior": float(dh[:, :2].mean() / max(dh[:, 8:-8].mean().item(), 1e-9)),
            "col_edge_vs_interior": float(dw[:, :2].mean() / max(dw[:, :8].mean().item(), 1e-9)),
        }
    res["tests"]["border_band"] = band

    out = Path(a.out) if a.out else Path(__file__).resolve().parent.parent / "runs" / f"boundary_{name}.json"
    out.write_text(json.dumps(res, indent=1))
    print(json.dumps(res["tests"], indent=1))
    print("wrote", out)


if __name__ == "__main__":
    main()

