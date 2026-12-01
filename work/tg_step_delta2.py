"""Where does the update diverge? For the small parameters, print torch's delta, tinygrad's delta and the
delta the shared gradient implies - and the gradient disagreement for the same parameter."""
import sys
from pathlib import Path

import numpy as np
import torch
from tinygrad import Tensor
from tinygrad.helpers import Context

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "work"))
from pbrnet import descriptor as D  # noqa: E402
from pbrnet import models as M  # noqa: E402
from tg_train import GPUData, GPUModel, ManualAdam, numpy_batch  # noqa: E402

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

m = M.build("descrconvgate_stat9hint2st2")
m.load_state_dict(torch.load(ROOT / "runs" / "r48_long" / "best.pt", map_location="cpu",
                             weights_only=True))
sd = {k: v.numpy().astype(np.float32) for k, v in m.state_dict().items()}
gm = GPUModel(sd)

x, y, gt = torch.from_numpy(x_np), torch.from_numpy(y_np), torch.from_numpy(gt_np)
m.train()
opt_t = torch.optim.Adam(m.parameters(), lr=3e-3)
opt_t.zero_grad(set_to_none=True)
o = m(x)
d = (o - y).abs()
loss_t = torch.where(d < 0.1, 0.5 * d * d / 0.1, d - 0.05).mean() + 1.0 * ((m.gate(x) - gt) ** 2).mean()
loss_t.backward()
old_t = {n: p.detach().clone() for n, p in m.named_parameters()}
grad_t = {n: p.grad.detach().clone() for n, p in m.named_parameters()}
torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0)
opt_t.step()

opt_g = ManualAdam(gm.params)
with Context(TRAINING=1):
    out_g, level = gm.forward(Tensor(x_np), train=True)
    dd = (out_g - Tensor(y_np)).abs()
    near = (dd < 0.1).float()
    lg = (near * 5.0 * dd * dd + (1 - near) * (dd - 0.05)).mean() \
        + 1.0 * ((level - Tensor(gt_np)) ** 2).mean()
    for p in gm.params:
        p.grad = None
    lg.backward()
    # realize every gradient now, before any parameter is written
    grads = [p.grad.numpy().copy() for p in gm.params]
    olds = [p.numpy().copy() for p in gm.params]
    lr_t = float(opt_g.step_size(3e-3))
    opt_g.apply(Tensor([lr_t]), clip=1.0)
    news = [p.numpy().copy() for p in gm.params]

# gm.params order: trunk 0..3 (w,b), out (w,b), g1 (w,b), g2 (w,b), c1, c2, b1.w, b1.b, b2.w, b2.b
order = ["trunk.0.weight", "trunk.0.bias", "trunk.2.weight", "trunk.2.bias", "trunk.4.weight",
         "trunk.4.bias", "trunk.6.weight", "trunk.6.bias", "out.weight", "out.bias", "g1.weight",
         "g1.bias", "g2.weight", "g2.bias", "c1.weight", "c2.weight", "b1.weight", "b1.bias",
         "b2.weight", "b2.bias"]
tmap = dict(m.named_parameters())

# what ManualAdam /should/ have done, from the gradients it was given
for i, name in enumerate(['trunk.0.weight', 'trunk.0.bias', 'g2.weight', 'g2.bias', 'c1.weight',
                          'out.bias', 'b1.bias']):
    pass
print('\nexpected-from-printed-gradient check (clip is inactive: ||g|| = 0.278 < 1):')
for i, name in enumerate(order):
    g = grads[i].astype(np.float64)
    exp = -lr_t * (0.1 * g) / (np.sqrt(0.001 * g * g) + 1e-8)
    got = (news[i] - olds[i]).astype(np.float64)
    print(f'  {name:16s} max|got-expected| {np.abs(got - exp).max():.3e}   '
          f'sign agreement {(np.sign(got) == np.sign(exp)).mean():.3f}')



print(f"{'param':16s} {'grad max|diff|':>14s} {'torch delta[0:2]':>26s} {'tg delta[0:2]':>26s}")
for i, name in enumerate(order):
    tp = tmap[name]
    # tinygrad stores the matmul weights transposed
    tw = tp.detach().numpy()
    if tw.shape != olds[i].shape:
        tw = tw.T
        gt_ = grad_t[name].numpy().T
    else:
        gt_ = grad_t[name].numpy()
    gdiff = np.abs(grads[i].reshape(-1) - gt_.reshape(-1) * (
        1.0 / max(1.0, torch.sqrt(sum((p.grad ** 2).sum() for p in m.parameters()) if False else
                                 torch.tensor(0.0))) if False else 1.0)).max()
    d_t = (tp.detach().numpy().T if tw.shape != tp.detach().numpy().shape else tp.detach().numpy())
    dt_t = (tmap[name].detach().numpy() - old_t[name].numpy()).reshape(-1)
    dt_g = (news[i] - olds[i]).reshape(-1)
    if dt_t.shape != dt_g.shape:
        dt_t = dt_t.reshape(olds[i].shape).T.reshape(-1) if False else dt_t
    print(f"{name:16s} {np.abs(grads[i].reshape(-1) - gt_.reshape(-1)).max():14.3e} "
          f"{np.array2string(dt_t[:2], precision=6, floatmode='fixed'):>26s} "
          f"{np.array2string(dt_g[:2], precision=6, floatmode='fixed'):>26s}")
