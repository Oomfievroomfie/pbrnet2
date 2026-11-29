"""Where the inference second goes: pyramid build, descriptor sampling, or the MLP."""
import sys
import time

import numpy as np
import torch

sys.path.insert(0, ".")
from pbrnet import data as DT
from pbrnet import descriptor as D
from pbrnet import infer as INF
from pbrnet import runs as RUN

torch.set_num_threads(6)
e = [x for x in DT.load_sets() if x["set"] == "AHM_handsaw_wood"][0]
alb, *_ = DT.load_arrays(e)
img = torch.from_numpy(alb.astype(np.float32) / 255.0).permute(2, 0, 1)
H, W = img.shape[-2:]
model, cfg = RUN.load_run("r18_convgate_noblur")
model.eval()
rows = 16


def clock(fn, reps=3):
    best = 1e9
    for _ in range(reps):
        t0 = time.perf_counter()
        with torch.no_grad():
            r = fn()
        best = min(best, time.perf_counter() - t0)
    return best, r


t_pyr, pyr = clock(lambda: D.build_pyramid(D.extend_img(img[None], "circular"), "circular"))
t_st, _ = clock(lambda: INF._stats(img, "circular"))
print(f"pyramid build        {t_pyr:6.3f} s")
print(f"whole-image stats    {t_st:6.3f} s")

# descriptor sampling alone, all rows
ys_all = torch.arange(H).repeat_interleave(W)
xs_all = torch.arange(0, W).repeat(H)


def sample_all():
    outs = []
    for s in range(0, len(ys_all), 16384):
        outs.append(D.sample_exact(pyr, ys_all[s : s + 16384], xs_all[s : s + 16384], H, W,
                                   "circular", torch.full((len(ys_all[s : s + 16384]),), 0.5)))
    return torch.cat(outs, 0)


t_desc, d_all = clock(sample_all, reps=2)
print(f"descriptor sampling  {t_desc:6.3f} s   ({len(ys_all) / t_desc / 1e6:.2f} Mpx/s)")

# MLP + conv + gate on a prepared full descriptor matrix
d = torch.cat([d_all, D.colour_feats(d_all)], 1)
d = torch.cat([d, torch.as_tensor(INF._stats(img, "circular"))[None].expand(len(d), -1)], 1)
t_mlp, _ = clock(lambda: model.predict(d), reps=3)
print(f"trunk+conv+gate      {t_mlp:6.3f} s   ({t_mlp / len(d) * 1e6:.2f} us/px)")
t_all, _ = clock(lambda: INF.full_map(model, img, "circular"), reps=2)
print(f"total full_map       {t_all:6.3f} s")
print(f"  descriptor share {100 * t_desc / t_all:.0f}%   mlp share {100 * t_mlp / t_all:.0f}%   "
      f"pyramid {100 * t_pyr / t_all:.0f}%")
