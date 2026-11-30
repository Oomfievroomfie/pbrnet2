"""Focused debug: the local operator's first layer, and the gate's pre-activation."""
import base64
import json
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "work"))
from pbrnet import data as DT  # noqa: E402
from pbrnet import descriptor as D  # noqa: E402
from pbrnet import runs as RUN  # noqa: E402

TAG, TEX = "r33_stat9hint2", "AA3_cauldron"
wj = json.loads((ROOT / "web" / "_test" / f"weights_{TAG}.json").read_text(encoding="utf-8"))
M = wj["meta"]


def f32(b64):
    return np.frombuffer(base64.b64decode(b64), dtype=np.float32)


sets = {e["set"]: e for e in DT.load_sets()}
alb, *_ = DT.load_arrays(sets[TEX])
H, W = alb.shape[:2]
img = np.ascontiguousarray(alb.astype(np.float32) / 255.0)
timg = torch.from_numpy(img).permute(2, 0, 1)
model, _ = RUN.load_run(TAG)
model.eval()

pyr = D.build_pyramid(D.extend_img(timg[None], "circular"), "circular")
cy, cx = H // 2, W // 2
desc = D.sample_exact(pyr, torch.tensor([cy]), torch.tensor([cx]), H, W, "circular",
                      torch.tensor([0.5]))
g = desc[:, 3:3 + 243].reshape(-1, 81, 3).permute(0, 2, 1).reshape(-1, 3, 9, 9)
with torch.no_grad():
    h1_ref = F.relu(model.b1(model.c1(g)))
    h2_ref = F.relu(model.b2(model.c2(h1_ref)))
    loc_ref = model._local(desc).numpy()[0]

print("model.c1 weight shape", tuple(model.c1.weight.shape))
print("model.b1 eps", model.b1.eps, "running_mean[:3]",
      np.round(model.b1.running_mean.detach().numpy()[:3], 4),
      "running_var[:3]", np.round(model.b1.running_var.detach().numpy()[:3], 4))
print("bn1 gamma[:3]", np.round(model.b1.weight.detach().numpy()[:3], 4),
      "beta[:3]", np.round(model.b1.bias.detach().numpy()[:3], 4))

# mirror version
c1 = f32(wj["conv1"]).reshape(12, 3, 3, 3)
conv = np.zeros((12, 7, 7), np.float32)
grid = g[0].numpy()
for o in range(12):
    for c in range(3):
        for ky in range(3):
            for kx in range(3):
                conv[o] += c1[o, c, ky, kx] * grid[c, ky:ky + 7, kx:kx + 7]
conv_ref = model.c1(g).detach().numpy()[0]
print(f"conv1: max |diff| {np.abs(conv - conv_ref).max():.6f}")

w, b = f32(wj["bn1"]["w"]), f32(wj["bn1"]["b"])
m, v = f32(wj["bn1"]["m"]), f32(wj["bn1"]["v"])
eps = wj["bn1"]["eps"]
bnm = (conv - m[:, None, None]) * (w / np.sqrt(v + eps))[:, None, None] + b[:, None, None]
bn_ref = model.b1(model.c1(g)).detach().numpy()[0]
print(f"bn1: max |diff| {np.abs(bnm - bn_ref).max():.6f}")

h1m = np.maximum(bnm, 0)
print(f"h1 relu: max |diff| {np.abs(h1m - h1_ref.detach().numpy()[0]).max():.6f}")
print(f"model._local vs my concatenation of h1/h2 stats:")
c1c = h1m[:, 3, 3]
c2w = f32(wj["conv2"]).reshape(12, 12, 3, 3)
conv2 = np.zeros((12, 5, 5), np.float32)
for o in range(12):
    for c in range(12):
        for ky in range(3):
            for kx in range(3):
                conv2[o] += c2w[o, c, ky, kx] * h1m[c, ky:ky + 5, kx:kx + 5]
w2, b2 = f32(wj["bn2"]["w"]), f32(wj["bn2"]["b"])
m2, v2 = f32(wj["bn2"]["m"]), f32(wj["bn2"]["v"])
h2m = np.maximum((conv2 - m2[:, None, None]) * (w2 / np.sqrt(v2 + wj["bn2"]["eps"]))[:, None, None]
                 + b2[:, None, None], 0)
print(f"  h2 max |diff| vs reference: "
      f"{np.abs(h2m - h2_ref.detach().numpy()[0]).max():.6f}")
c2c = h2m[:, 2, 2]
locm = np.concatenate([c1c, c2c, np.abs(h1m - c1c[:, None, None]).mean((1, 2)), h1m.mean((1, 2))])
print(f"  local feature max |diff|: {np.abs(locm - loc_ref).max():.6f}")
print("  loc_ref[:6] ", np.round(loc_ref[:6], 4))
print("  loc_mine[:6]", np.round(locm[:6], 4))

# gate pre-activation
gstats = np.load(ROOT / "data" / "gstats.npy")  # not the same image; just to see magnitudes
g1W = f32(wj["gate1"]["w"]).reshape(32, -1)
g1B = f32(wj["gate1"]["b"])
g2W = f32(wj["gate2"]["w"]).reshape(-1)
S = wj["stat"]
print("\ngate1 weight |max|", np.abs(g1W).max(), " gate2 weight |max|", np.abs(g2W).max())
