"""Time a full-spec evaluation, per set, for one descriptor model and one conv model."""
import sys
import time

import numpy as np
import torch

from pbrnet import data as DT
from pbrnet import evaluate as EV
from pbrnet import infer as INF
from pbrnet import runs as RUN

torch.set_num_threads(6)
splits = DT.make_splits()
spec_name = sys.argv[1] if len(sys.argv) > 1 else "dev"
tags = sys.argv[2:] or ["r7_msunet"]
spec = EV.SPECS[spec_name]
pts = EV._points(spec, splits)
print(f"spec {spec_name}: {len(pts)} crops, {sum(len(p['ys']) for p in pts)} px", flush=True)

for tag in tags:
    model, cfg = RUN.load_run(tag)
    is_desc = getattr(model, "descriptor_model", False)
    t0 = time.perf_counter()
    slow = []
    if is_desc:
        t = time.perf_counter()
        desc = EV._descriptors(pts, "circular", getattr(model, "needs_stats", False))
        print(f"{tag}: descriptor cache {time.perf_counter()-t:.1f}s shape={desc.shape}", flush=True)
        t = time.perf_counter()
        outs = []
        with torch.no_grad():
            for s in range(0, len(desc), 8192):
                x = torch.from_numpy(np.asarray(desc[s : s + 8192], dtype=np.float32))
                outs.append(model.predict(x).numpy())
        print(f"{tag}: forward {time.perf_counter()-t:.1f}s", flush=True)
        preds = np.concatenate(outs, 0)
    else:
        buf, cur, img = [], None, None
        tprev = time.perf_counter()
        with torch.no_grad():
            for i, p in enumerate(pts):
                if cur is None or p["entry"]["set"] != cur["set"]:
                    cur = p["entry"]
                    alb, *_ = DT.load_arrays(cur)
                    img = torch.from_numpy(alb.astype(np.float32) / 255.0).permute(2, 0, 1)
                    INF.set_global(model, img)
                y = INF.predict_region(model, img, p["y0"], p["x0"], p["size"], "circular")
                buf.append(y[:, p["iy"], p["ix"]].numpy().T)
                now = time.perf_counter()
                if now - tprev > 0.5:
                    slow.append((round(now - tprev, 2), p["entry"]["set"], p["entry"]["width"], p["entry"]["height"]))
                    tprev = now
                if i % 64 == 0:
                    print(f"  {i}/{len(pts)} {now-t0:.1f}s", flush=True)
        preds = np.concatenate(buf, 0)
        print(f"{tag}: slow sets (>0.5s): {slow[:10]}", flush=True)
    dt = time.perf_counter() - t0
    tgt = np.concatenate([p["tgt"] for p in pts], 0)
    mae = np.abs(np.clip(preds, 0, 1) - tgt).mean(0)
    print(f"{tag}: TOTAL {dt:.1f}s  mae={np.round(mae,4)}", flush=True)
