"""Holdout metric for the coarse-output lattice, evaluated only where the metric looks.

Per set: exact descriptors on the lattice nodes -> network at the nodes -> blend the three outputs to
the sample points.  No full-image map and no 672-channel upsample, so a 384-set pass takes minutes.
stride=1 in the same harness is the control: it has to reproduce the recorded exact numbers, else the
harness is wrong.
"""
import argparse
import json
import sys
import time

import numpy as np

sys.path.insert(0, ".")
import torch

from pbrnet import data as DT
from pbrnet import descriptor as D
from pbrnet import evaluate as EV
from pbrnet import infer as INF
from pbrnet import runs as RUN


def make_net(model, colour, st):
    def net(d):
        if colour:
            d = torch.cat([d, D.colour_feats(d)], 1)
        if st is not None:
            d = torch.cat([d, st.expand(len(d), -1)], 1)
        return torch.cat([model.predict(d[s : s + 8192]) for s in range(0, len(d), 8192)], 0)

    return net


def set_predictions(model, entry, ps, mode, strides):
    alb, *_ = DT.load_arrays(entry)
    img = torch.from_numpy(alb.astype(np.float32) / 255.0).permute(2, 0, 1)
    H, W = img.shape[-2:]
    with torch.no_grad():
        pyr = D.build_pyramid(D.extend_img(img[None], mode), mode)
        st = (torch.as_tensor(INF._stats(img, mode))[None]
              if getattr(model, "needs_stats", False) else None)
        net = make_net(model, bool(getattr(model, "needs_colour", False)), st)
        out = {}
        for stride in strides:
            buf = []
            if stride == 1:
                for p in ps:
                    ys = torch.as_tensor(p["ys"])
                    xs = torch.as_tensor(p["xs"])
                    d = D.sample_exact(pyr, ys, xs, H, W, mode, torch.full((len(ys),), 0.5))
                    buf.append(net(d))
            else:
                ny = (H + stride - 1) // stride + 1
                nx = (W + stride - 1) // stride + 1
                gy, gx = torch.meshgrid(torch.arange(ny) * stride, torch.arange(nx) * stride,
                                        indexing="ij")
                d = D.sample_exact(pyr, gy.reshape(-1), gx.reshape(-1), H, W, mode,
                                   torch.full((ny * nx,), 0.5))
                coarse = net(d).reshape(ny, nx, 3)
                for p in ps:
                    ys = torch.as_tensor(p["ys"])
                    xs = torch.as_tensor(p["xs"])
                    buf.append(D.blend_sampled(coarse, ys, xs, H, W, mode, stride))
            out[stride] = torch.cat(buf, 0).numpy()
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="r18_convgate_noblur")
    ap.add_argument("--spec", default="hold")
    ap.add_argument("--strides", nargs="+", type=int, default=[1, 2, 4])
    ap.add_argument("--mode", default="circular")
    ap.add_argument("--check", type=int, default=2,
                    help="cross-check point-mode against the full-image map on this many sets")
    a = ap.parse_args()
    torch.set_num_threads(6)
    model, cfg = RUN.load_run(a.tag)
    model.eval()
    splits = DT.make_splits()
    pts = EV.points_for(a.spec, splits)
    tgt = np.concatenate([p["tgt"] for p in pts], 0)

    groups = []
    for p in pts:
        if groups and groups[-1][0] == p["entry"]["set"]:
            groups[-1][1].append(p)
        else:
            groups.append((p["entry"]["set"], [p]))
    print(f"{len(groups)} sets, {len(pts)} point blocks, {len(tgt)} predictions", flush=True)

    preds = {s: [] for s in a.strides}
    res = {}
    t0 = time.perf_counter()
    for k, (name, ps) in enumerate(groups):
        got = set_predictions(model, ps[0]["entry"], ps, a.mode, a.strides)
        for s in a.strides:
            preds[s].append(got[s])
        if (k + 1) % 48 == 0:
            el = time.perf_counter() - t0
            print(f"  {k + 1}/{len(groups)} sets {el:.0f} s "
                  f"(eta {el / (k + 1) * (len(groups) - k - 1):.0f} s)", flush=True)

    for s in a.strides:
        pred = np.clip(np.concatenate(preds[s], 0), 0.0, 1.0)
        err = pred - tgt
        mae = np.abs(err).mean(0)
        mse = (err**2).mean(0)
        starts, i = [], 0
        for name, ps in groups:
            n = sum(len(p["tgt"]) for p in ps)
            starts.append((i, i + n))
            i += n
        pmae = np.mean([np.abs(err[x:y]).mean(0) for x, y in starts], 0)
        res[f"stride{s}"] = dict(mae=mae.tolist(), mse=mse.tolist(), macro_mae=pmae.tolist(),
                                 mean_mse=float(mse.mean()), metal_mae=float(mae[2]))
        print(f"stride {s}: mae={np.round(mae, 4).tolist()} mse={np.round(mse, 5).tolist()} "
              f"mean_mse={mse.mean():.5f} metal_mae={mae[2]:.4f}", flush=True)

    for name, ps in groups[: a.check]:
        entry = ps[0]["entry"]
        alb, *_ = DT.load_arrays(entry)
        img = torch.from_numpy(alb.astype(np.float32) / 255.0).permute(2, 0, 1)
        for s in a.strides:
            if s == 1:
                continue
            y = INF.coarse_map(model, img, a.mode, s).numpy()
            got = set_predictions(model, entry, ps, a.mode, [s])[s]
            d = 0.0
            i = 0
            for p in ps:
                n = len(p["ys"])
                d = max(d, float(np.abs(got[i : i + n] - y[:, p["ys"], p["xs"]].T).max()))
                i += n
            print(f"  check {name} s{s}: max |point-mode - full-image| {d:.2e}", flush=True)

    out = f"../runs/coarse_hold_{a.tag}.json"
    json.dump(res, open(out, "w"), indent=1)
    print("wrote", out)


if __name__ == "__main__":
    main()
