"""One step of training, tinygrad vs torch, on the same batch from the same weights.

If the gradients and the updated parameters agree, the forward/loss/optimizer port is right and any
remaining difference has to come from the sequence of batches. If they disagree, the max|diff| per
parameter says where.
"""
import sys
from pathlib import Path

import numpy as np
import torch
from tinygrad import Tensor
from tinygrad.helpers import Context

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "work"))
from pbrnet import data as DT  # noqa: E402
from pbrnet import descriptor as D  # noqa: E402
from pbrnet import models as M  # noqa: E402
from tg_train import GPUData, GPUModel, ManualAdam, numpy_batch  # noqa: E402

INIT = sys.argv[1] if len(sys.argv) > 1 else "r48_long"
B = 64
rng = np.random.default_rng(0)
data = GPUData("train", True, True, True)
perms = [(p[:, None] * 3 + np.arange(3)[None, :]).reshape(-1).astype(np.int32)
         for _, p in D.permutations()]
sel = data.draw(B, rng)
k, tint, gain, gmask, gam, hmask = data.picks(B, rng, perms, 0.5, 0.5, True)
x_np = numpy_batch(data, sel, k, tint, gain, gmask, gam, hmask, perms)
y_np = np.load(ROOT / "data" / "baseline_pool" / "tgt.npy")[sel].astype(np.float32)
gt_np = data.has_metal[data.setidx[sel]].reshape(B, 1).astype(np.float32)

if INIT == "fresh":
    torch.manual_seed(0)
    m = M.build("descrconvgate_stat9hint2st2")
else:
    m = M.build("descrconvgate_stat9hint2st2")
    m.load_state_dict(torch.load(ROOT / "runs" / INIT / "best.pt", map_location="cpu", weights_only=True))
sd = {k: v.numpy().astype(np.float32) for k, v in m.state_dict().items()}
gm = GPUModel(sd)

x = torch.from_numpy(x_np)
y = torch.from_numpy(y_np)
gt = torch.from_numpy(gt_np)

# ---- torch, train mode, exactly work/train.py's step
m.train()
opt_t = torch.optim.Adam(m.parameters(), lr=3e-3)
opt_t.zero_grad(set_to_none=True)
out_t = m(x)
d = (out_t - y).abs()
loss_t = torch.where(d < 0.1, 0.5 * d * d / 0.1, d - 0.05).mean()
loss_t = loss_t + 1.0 * ((m.gate(x) - gt) ** 2).mean()
loss_t.backward()
torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0)
opt_t.step()

# ---- tinygrad, same step
opt_g = ManualAdam(gm.params)
xg, yg, gtg = Tensor(x_np), Tensor(y_np), Tensor(gt_np)
with Context(TRAINING=1):
    out_g, level = gm.forward(xg, train=True)
    og, lg = out_g.numpy(), level.numpy()
    print(f"forward (train mode): max|diff| {np.abs(og - out_t.detach().numpy()).max():.2e}   "
          f"gate max|diff| {np.abs(lg - m.gate(x).detach().numpy()).max():.2e}")
    print(f"       prediction range torch [{out_t.min().item():.3f}, {out_t.max().item():.3f}] "
          f"tinygrad [{og.min():.3f}, {og.max():.3f}]")
    dd = (out_g - yg).abs()
    near = (dd < 0.1).float()
    lg_loss = (near * 5.0 * dd * dd + (1 - near) * (dd - 0.05)).mean()
    lg_loss = lg_loss + 1.0 * ((level - gtg) ** 2).mean()
    print(f"loss: torch {loss_t.item():.6f}  tinygrad {lg_loss.numpy().item():.6f}")
    for p in gm.params:
        p.grad = None
    lg_loss.backward()

    tmap = dict(m.named_parameters())
    gmap = {}
    for i, idx in enumerate((0, 2, 4, 6)):
        gmap[f"trunk.{idx}.weight"] = gm.trunk[i][0]
        gmap[f"trunk.{idx}.bias"] = gm.trunk[i][1]
    gmap["out.weight"] = gm.out[0]
    gmap["out.bias"] = gm.out[1]
    gmap["g1.weight"] = gm.g1[0]
    gmap["g1.bias"] = gm.g1[1]
    gmap["g2.weight"] = gm.g2[0]
    gmap["g2.bias"] = gm.g2[1]
    gmap["c1.weight"] = gm.c1.reshape(*tmap["c1.weight"].shape)
    gmap["c2.weight"] = gm.c2.reshape(*tmap["c2.weight"].shape)
    gmap["b1.weight"] = gm.bns[0][0]
    gmap["b1.bias"] = gm.bns[0][1]
    gmap["b2.weight"] = gm.bns[1][0]
    gmap["b2.bias"] = gm.bns[1][1]

    print("\ngradients after clip_grad_norm_(1.0): torch vs tinygrad (pre-clip comparison first)")
    worst = []
    for name, tp in tmap.items():
        gt_ = gmap[name]
        if gt_.grad is None:
            print(f"  {name:16s} tinygrad grad is None")
            continue
        gn = gt_.grad.numpy().reshape(tp.shape) if gt_.shape == tp.shape else \
            gt_.grad.numpy().reshape(tp.shape[1], tp.shape[0]).T
        print(f"  {name:16s} torch|g| {tp.grad.abs().max().item():.3e}  tg|g| {np.abs(gn).max():.3e}  "
              f"max|diff| {np.abs(gn - tp.grad.numpy()).max():.3e}")
        worst.append(np.abs(gn - tp.grad.numpy()).max())

    opt_g.apply(Tensor([float(opt_g.step_size(3e-3))]), clip=1.0)
    print("\nparameters after one Adam step (lr 3e-3, clip 1.0):")
    for name, tp in tmap.items():
        gn = gmap[name]
        gn = gn.numpy().reshape(tp.shape) if gn.shape == tp.shape else \
            gn.numpy().reshape(tp.shape[1], tp.shape[0]).T
        print(f"  {name:16s} max|diff| {np.abs(gn - tp.detach().numpy()).max():.3e}  "
              f"scale {np.abs(tp.detach().numpy()).max():.3e}")
    print(f"loss sum check: {[round(float(w), 3) for w in DT.load_sets()[:1][0].keys() if False]}")
