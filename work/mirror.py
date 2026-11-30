"""Stage-by-stage comparison: numpy mirror of the JS vs PyTorch, on one pixel.

Each stage is compared against the real implementation, so whichever stage diverges is the bug.
"""
import base64
import json
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "work"))
from build_stats import stats_from_image  # noqa: E402
from pbrnet import data as DT  # noqa: E402
from pbrnet import descriptor as D  # noqa: E402
from pbrnet import infer as INF  # noqa: E402
from pbrnet import runs as RUN  # noqa: E402

TAG, TEX = "r33_stat9hint2", "AA3_cauldron"
wj = json.loads((ROOT / "web" / "_test" / f"weights_{TAG}.json").read_text(encoding="utf-8"))
M = wj["meta"]
EXT = M["ext"]


def f32(b64):
    return np.frombuffer(base64.b64decode(b64), dtype=np.float32)


sets = {e["set"]: e for e in DT.load_sets()}
alb, *_ = DT.load_arrays(sets[TEX])
H, W = alb.shape[:2]
img = np.ascontiguousarray(alb.astype(np.float32) / 255.0)
timg = torch.from_numpy(img).permute(2, 0, 1)

# ---------------------------------------------------------------- pyramid, mirror style
def pad_dim(a, dim, n, mode):
    if mode == "circular":
        idx = np.arange(n) % a.shape[dim]
        return np.concatenate([a, np.take(a, idx, axis=dim)], axis=dim)
    edge = np.take(a, [a.shape[dim] - 1], axis=dim)
    return np.concatenate([a, np.repeat(edge, n, axis=dim)], axis=dim)


def down2(a, mode):
    for dim in (1, 2):
        if a.shape[dim] % 2:
            a = pad_dim(a, dim, 1, mode)
    a = pad_dim(a, 1, 2, mode)
    a = pad_dim(a, 2, 2, mode)
    h, w = a.shape[1] // 2, a.shape[2] // 2
    return a[:, : 2 * h, : 2 * w].reshape(3, h, 2, w, 2).mean((2, 4))


def up2(a, tw, th):
    m = a.shape[1] - 1
    out = np.empty((3, 2 * m, a.shape[2]), np.float32)
    out[:, 0::2, :] = a[:, :m, :]
    out[:, 1::2, :] = 0.5 * (a[:, :m, :] + a[:, 1:, :])
    m2 = out.shape[2] - 1
    out2 = np.empty((3, out.shape[1], 2 * m2), np.float32)
    out2[:, :, 0::2] = out[:, :, :m2]
    out2[:, :, 1::2] = 0.5 * (out[:, :, :m2] + out[:, :, 1:])
    return out2[:, :th, :tw]


ext_arr = np.empty((3, H + 2 * EXT, W + 2 * EXT), np.float32)
iy = np.arange(-EXT, H + EXT) % H
ix = np.arange(-EXT, W + EXT) % W
ext_arr[:] = img[iy][:, ix].transpose(2, 0, 1)

ds, cur = [], ext_arr
for k in range(1, 9):
    dk = down2(cur, "circular")
    ds.append(dk)
    if k < 8:
        cur = up2(dk, ext_arr.shape[2], ext_arr.shape[1])
print("pyramid sizes", [d.shape[1:] for d in ds[:3]], "...", ds[-1].shape[1:])


def fetch(k, fy, fx):
    if k == 0:
        return ext_arr[:, fy, fx]
    d = ds[k - 1]
    iy0, ix0 = fy >> 1, fx >> 1
    wy = 0.5 if (fy & 1) else 0.0
    wx = 0.5 if (fx & 1) else 0.0
    iy1 = min(iy0 + 1, d.shape[1] - 1)
    ix1 = min(ix0 + 1, d.shape[2] - 1)
    left = (d[:, iy0, ix0] + d[:, iy1, ix0]) * 0.5 if wy else d[:, iy0, ix0]
    right = (d[:, iy0, ix1] + d[:, iy1, ix1]) * 0.5 if wy else d[:, iy0, ix1]
    return (left + right) * 0.5 if wx else left


# ---------------------------------------------------------------- stage 1: gstats
mine = np.zeros(54, np.float32)
for k in range(9):
    ys, xs = np.meshgrid(np.arange(H), np.arange(W), indexing="ij")
    vals = np.stack([fetch(k, y + EXT, x + EXT) for y in range(0, H, 16) for x in range(0, W, 16)], 1)
    mine[6 * k:6 * k + 3] = vals.mean(1)
    mine[6 * k + 3:6 * k + 6] = np.maximum(vals.std(1), 1e-4)
ref = stats_from_image(timg[None], "circular").numpy()
print(f"stage 1 gstats (sampled every 16 px): max |diff| {np.abs(mine - ref).max():.5f}")
print("  mine[:6]", np.round(mine[:6], 3), "\n  ref [:6]", np.round(ref[:6], 3))

# ---------------------------------------------------------------- stage 2: descriptor
pyr_t = D.build_pyramid(D.extend_img(timg[None], "circular"), "circular")
cy, cx = H // 2, W // 2
dref = D.sample_exact(pyr_t, torch.tensor([cy]), torch.tensor([cx]), H, W, "circular",
                      torch.tensor([0.5])).numpy()[0]
OFFS = M["offsets"]
LSTART, LCOUNT, ZERO = M["level_start"], M["level_count"], M["zero_slot"]
dmine = np.zeros(672, np.float32)
dmine[:3] = 0.5
idx = 3
centres = np.zeros((9, 3), np.float32)
for k in range(9):
    for i in range(LCOUNT[k]):
        dy, dx = OFFS[k and LSTART[k] + i or i]
        yy, xx = (cy + dy) % H, (cx + dx) % W
        v = fetch(k, yy + EXT, xx + EXT)
        dmine[idx:idx + 3] = v
        idx += 3
        if LSTART[k] + i == ZERO[k]:
            centres[k] = v
print(f"stage 2 descriptor: max |diff| {np.abs(dmine - dref).max():.6f}")

# ---------------------------------------------------------------- stage 3: chroma
chroma_ref = D.colour_feats(torch.from_numpy(dref[None])).numpy()[0]
chroma_mine = np.zeros(27, np.float32)
for k in range(9):
    r, g, b = centres[k]
    chroma_mine[3 * k] = max(r, g, b) - min(r, g, b)
    chroma_mine[3 * k + 1] = r - b
    chroma_mine[3 * k + 2] = g - b
print(f"stage 3 chroma: max |diff| {np.abs(chroma_mine - chroma_ref).max():.6f}")

# ---------------------------------------------------------------- stage 4: local operator
model, _ = RUN.load_run(TAG)
model.eval()
with torch.no_grad():
    loc_ref = model._local(torch.from_numpy(dref[None])).numpy()[0]
c1 = f32(wj["conv1"]).reshape(12, 3, 3, 3)
c2 = f32(wj["conv2"]).reshape(12, 12, 3, 3)


def bn4(x, o):
    w, b, m, v = f32(o["w"]), f32(o["b"]), f32(o["m"]), f32(o["v"])
    return (x - m[:, None, None]) * (w / np.sqrt(v + o["eps"]))[:, None, None] + b[:, None, None]


def conv(x, w):
    C, Hh, Ww = x.shape
    out = np.zeros((w.shape[0], Hh - 2, Ww - 2), np.float32)
    for o in range(w.shape[0]):
        for c in range(C):
            for ky in range(3):
                for kx in range(3):
                    out[o] += w[o, c, ky, kx] * x[c, ky:ky + Hh - 2, kx:kx + Ww - 2]
    return out


grid = dref[3:3 + 243].reshape(9, 9, 3).transpose(2, 0, 1)
h1 = bn4(conv(grid, c1), wj["bn1"])
h1 = np.where(h1 > 0, h1, 0.1 * h1)
h2 = bn4(conv(h1, c2), wj["bn2"])
h2 = np.where(h2 > 0, h2, 0.1 * h2)
c1c, c2c = h1[:, 3, 3], h2[:, 2, 2]
loc_mine = np.concatenate([c1c, c2c, np.abs(h1 - c1c[:, None, None]).mean((1, 2)), h1.mean((1, 2))])
print(f"stage 4 local: max |diff| {np.abs(loc_mine - loc_ref).max():.6f}")

# ---------------------------------------------------------------- stage 5: statistics head
S = wj["stat"]
t = np.tanh(f32(S["w0"]).reshape(32, 54) @ ((ref - f32(S["mu"])) / f32(S["sd"])) + f32(S["b0"]))
u = np.tanh(f32(S["w1"]).reshape(16, 32) @ t + f32(S["b1"]))
z = f32(S["w2"]).reshape(9, 16) @ u + f32(S["b2"]) + f32(S["zmu"])
s9 = np.concatenate([1 / (1 + np.exp(-z[:3])), np.exp(z[3:])])
with torch.no_grad():
    s9_ref = model.head9(torch.from_numpy(ref[None])).numpy()[0]
print(f"stage 5 statistics: max |diff| {np.abs(s9 - s9_ref).max():.6f}")
print("  mine", np.round(s9, 3), "\n  ref ", np.round(s9_ref, 3))

# ---------------------------------------------------------------- stage 6: trunk + head + gate
def layer(o):
    w, b = f32(o["w"]), f32(o["b"])
    return w.reshape(len(b), -1), b


trunk = [layer(o) for o in wj["trunk"]]
outW, outB = layer(wj["out"])
g1W, g1B = layer(wj["gate1"])
g2W, g2B = layer(wj["gate2"])
hint = 0.5
f = np.concatenate([dref, chroma_ref, loc_ref, s9_ref]).astype(np.float32)
x = f.copy()
for w, b in trunk:
    x = w @ x + b
    x = np.where(x > 0, x, 0.1 * x)
logits = outW @ x + outB
inp = np.concatenate([ref.astype(np.float32), [hint], s9_ref.astype(np.float32)])
hg = np.maximum(g1W @ inp + g1B, 0)
gv = 1 / (1 + np.exp(-(g2W[0] @ hg + g2B[0])))
act = 1.2 / (1 + np.exp(-logits)) - 0.1
print(f"stage 6 logits {np.round(logits, 4)} gate {gv:.4f} -> "
      f"r/ao/m {act[0]:.4f} {act[1]:.4f} {act[2] * gv:.4f}")
