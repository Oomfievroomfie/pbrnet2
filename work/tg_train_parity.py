"""10 identical training steps: tinygrad (jit, device batch) vs torch (work/train.py's step).

Same initialisation, same batches (the batcher is bit-identical, work/batch_parity.py), same lr, same
clip, same loss. After each step, compare every parameter against torch. The first step at which they
diverge, and by how much, localises any remaining difference in the training pipeline.
"""
import sys
from pathlib import Path

import numpy as np
import torch
from tinygrad import Tensor, TinyJit
from tinygrad.helpers import Context

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "work"))
from pbrnet import descriptor as D  # noqa: E402
from pbrnet import models as M  # noqa: E402
from tg_train import GPUData, GPUModel, ManualAdam, numpy_batch  # noqa: E402

STEPS = int(sys.argv[1]) if len(sys.argv) > 1 else 10
B = 64
LR = 3e-3

# --- torch side, exactly work/train.py
torch.manual_seed(0)
np.random.seed(0)
tm = M.build("descrconvgate_stat9hint2st2")
tm.train()
opt_t = torch.optim.Adam(tm.parameters(), lr=LR)

# --- tinygrad side, same weights
sd = {k: v.detach().numpy().astype(np.float32) for k, v in tm.state_dict().items()}
gm = GPUModel(sd)
opt_g = ManualAdam(gm.params)

rng = np.random.default_rng(0)
data = GPUData("train", True, True, True)
perms = [(p[:, None] * 3 + np.arange(3)[None, :]).reshape(-1).astype(np.int32)
         for _, p in D.permutations()]
tgt_all = np.load(ROOT / "data" / "baseline_pool" / "tgt.npy")

order = ["trunk.0.weight", "trunk.0.bias", "trunk.2.weight", "trunk.2.bias", "trunk.4.weight",
         "trunk.4.bias", "trunk.6.weight", "trunk.6.bias", "out.weight", "out.bias", "g1.weight",
         "g1.bias", "g2.weight", "g2.bias", "c1.weight", "c2.weight", "b1.weight", "b1.bias",
         "b2.weight", "b2.bias"]
tmap = dict(tm.named_parameters())


def tg_param(i, name):
    t = W[i]          # the step's output; gm.params is frozen at the trace-time tensors
    tp = tmap[name].detach()
    return t.numpy().reshape(tp.shape) if t.shape == tp.shape else t.numpy().reshape(tp.shape[1],
                                                                                       tp.shape[0]).T


@TinyJit
def step_jit(sel, tint, gain, gmask, gam, hmask, flatperm, step, *rest):
    W = list(rest[0:20])
    M = list(rest[20:40])
    V = list(rest[40:60])
    bn_in = list(rest[60:64])
    gm.set_params(W)
    from tg_train import build_batch
    x, y, gt = build_batch(data, sel, 0, tint, gain, gmask, gam, hmask, [flatperm],
                           data.zero_idx, B)
    out, level = gm.forward(x, train=True)
    d = (out - y).abs()
    near = (d < 0.1).float()
    loss = (near * 5.0 * d * d + (1 - near) * (d - 0.05)).mean() + ((level - gt) ** 2).mean()
    for w in W:
        w.grad = None
    loss.backward()
    W2, M2, V2 = opt_g.update(W, M, V, step, clip=1.0)
    return (loss, *W2, *M2, *V2, *gm.bn_carry(bn_in))


W = list(gm.params)
M = list(opt_g.m)
V = list(opt_g.v)
bn_dev = [Tensor(a) for a in gm.bn_state0()]
NOBN = len(sys.argv) > 2 and sys.argv[2] == 'nobn'
print(f"{'step':>4s} " + " ".join(f"{n.split('.')[0][:6]:>8s}" for n in order[:8]))
worst = {n: 0.0 for n in order}
with Context(TRAINING=1):
    for s in range(STEPS):
        sel = data.draw(B, rng)
        k, tint, gain, gmask, gam, hmask = data.picks(B, rng, perms, 0.5, 0.5, True)
        x_np = numpy_batch(data, sel, k, tint, gain, gmask, gam, hmask, perms)
        y_np = tgt_all[sel].astype(np.float32)
        gt_np = data.has_metal[data.setidx[sel]].reshape(B, 1).astype(np.float32)

        # torch
        opt_t.zero_grad(set_to_none=True)
        o = tm(torch.from_numpy(x_np))
        d = (o - torch.from_numpy(y_np)).abs()
        loss_t = torch.where(d < 0.1, 0.5 * d * d / 0.1, d - 0.05).mean() \
            + ((tm.gate(torch.from_numpy(x_np)) - torch.from_numpy(gt_np)) ** 2).mean()
        loss_t.backward()
        torch.nn.utils.clip_grad_norm_(tm.parameters(), 1.0)
        opt_t.step()

        # tinygrad
        res = step_jit(Tensor(sel.astype(np.int32)), Tensor(tint), Tensor(gain), Tensor(gmask),
                       Tensor(gam), Tensor(hmask), Tensor(perms[k]),
                       Tensor(opt_g.step_size(LR)), *W, *M, *V, *bn_dev)
        res[0].realize()
        W, M, V = list(res[1:21]), list(res[21:41]), list(res[41:61])
        bn_dev = list(res[61:65])
        Tensor.realize(*res[1:])

        diffs = []
        for i, name in enumerate(order):
            df = np.abs(tg_param(i, name) - tmap[name].detach().numpy()).max()
            worst[name] = max(worst[name], float(df))
            diffs.append(df)
        print(f"{s + 1:4d} " + " ".join(f"{d:8.1e}" for d in diffs[:8]) +
              f"   loss torch {loss_t.item():.5f} tinygrad {res[0].item():.5f}")
print("worst over steps, per parameter:")
for name in order:
    print(f"  {name:16s} {worst[name]:.3e}")
