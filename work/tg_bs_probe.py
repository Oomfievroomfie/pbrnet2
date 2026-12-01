"""Where the step time goes as the batch grows: host enqueue vs device work, at several batch sizes.

The trainer's own step is used, with the same flat-state interface, so the numbers are the ones the real
run sees. For each batch size it reports:
  enqueue  - time for the jit call plus res[0].realize(), i.e. host-side graph construction and issue
  full     - the same plus realizing the four state tensors (what the training loop does)
  sync     - the full step plus .item(), which waits for the device
plus the implied px/ms for each.
"""
import sys
import time
from pathlib import Path

import numpy as np
import torch
from tinygrad import Device, Tensor, TinyJit
from tinygrad.helpers import Context

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "work"))
from pbrnet import descriptor as D  # noqa: E402
from pbrnet import models as M  # noqa: E402
from tg_train import (GPUData, GPUModel, ManualAdam, build_batch, flat_pack,  # noqa: E402
                      flat_unpack)

torch.manual_seed(0)
sd = {k: v.numpy().astype(np.float32) for k, v in M.build(
    "descrconvgate_stat9hint2st2").state_dict().items()}
model = GPUModel(sd)
opt = ManualAdam(model.params)
data = GPUData("train", True, True, True)
perms = [(p[:, None] * 3 + np.arange(3)[None, :]).reshape(-1).astype(np.int32)
         for _, p in D.permutations()]
rng = np.random.default_rng(0)
REPS = 60


def run(B):
    @TinyJit
    def step(sel, tint, gain, gmask, gam, hmask, flatperm, st, wf, mf, vf, *bn_in):
        W = flat_unpack(wf)
        model.set_params(W)
        x, y, gt = build_batch(data, sel, 0, tint, gain, gmask, gam, hmask, [flatperm],
                               data.zero_idx, B)
        out, level = model.forward(x, train=True)
        d = (out - y).abs()
        near = (d < 0.1).float()
        loss = (near * 5.0 * d * d + (1 - near) * (d - 0.05)).mean() + ((level - gt) ** 2).mean()
        for w in W:
            w.grad = None
        loss.backward()
        W2, M2, V2 = opt.update(W, flat_unpack(mf), flat_unpack(vf), st, clip=1.0)
        return (loss, flat_pack(W2), flat_pack(M2), flat_pack(V2), *model.bn_carry(list(bn_in)))

    wf, mf, vf = flat_pack(list(model.params)), flat_pack(list(opt.m)), flat_pack(list(opt.v))
    bn = [Tensor(a) for a in model.bn_state0()]
    out = {}
    with Context(TRAINING=1):
        # warm: the first calls are eager, the second is the capture, then replays
        for i in range(3):
            sel = data.draw(B, rng)
            k, tint, gain, gmask, gam, hmask = data.picks(B, rng, perms, 0.5, 0.5, True)
            args = (Tensor(sel.astype(np.int32)), Tensor(tint), Tensor(gain), Tensor(gmask),
                    Tensor(gam), Tensor(hmask), Tensor(perms[k]), Tensor(opt.step_size(3e-3)),
                    wf, mf, vf, *bn)
            res = step(*args)
            if i == 2:
                t0 = time.perf_counter()
                for _ in range(REPS):                      # enqueue only
                    sel = data.draw(B, rng)
                    k, tint, gain, gmask, gam, hmask = data.picks(B, rng, perms, 0.5, 0.5, True)
                    a = (Tensor(sel.astype(np.int32)), Tensor(tint), Tensor(gain), Tensor(gmask),
                         Tensor(gam), Tensor(hmask), Tensor(perms[k]),
                         Tensor(opt.step_size(3e-3)), wf, mf, vf, *bn)
                    r = step(*a)
                    r[0].realize()
                out["enqueue"] = (time.perf_counter() - t0) / REPS * 1e3
                t0 = time.perf_counter()
                for _ in range(REPS):                      # + state realizes (the trainer's loop)
                    sel = data.draw(B, rng)
                    k, tint, gain, gmask, gam, hmask = data.picks(B, rng, perms, 0.5, 0.5, True)
                    a = (Tensor(sel.astype(np.int32)), Tensor(tint), Tensor(gain), Tensor(gmask),
                         Tensor(gam), Tensor(hmask), Tensor(perms[k]),
                         Tensor(opt.step_size(3e-3)), wf, mf, vf, *bn)
                    r = step(*a)
                    r[0].realize()
                    _, wf, mf, vf, *bn = r
                    Tensor.realize(*r[1:])
                out["full"] = (time.perf_counter() - t0) / REPS * 1e3
                t0 = time.perf_counter()
                for _ in range(REPS):                      # + a host wait
                    sel = data.draw(B, rng)
                    k, tint, gain, gmask, gam, hmask = data.picks(B, rng, perms, 0.5, 0.5, True)
                    a = (Tensor(sel.astype(np.int32)), Tensor(tint), Tensor(gain), Tensor(gmask),
                         Tensor(gam), Tensor(hmask), Tensor(perms[k]),
                         Tensor(opt.step_size(3e-3)), wf, mf, vf, *bn)
                    r = step(*a)
                    float(r[0].numpy()[()])
                    _, wf, mf, vf, *bn = r
                out["sync"] = (time.perf_counter() - t0) / REPS * 1e3
    print(f"B={B:6d}  enqueue {out['enqueue']:7.2f} ms ({B / out['enqueue']:6.1f} px/ms)  "
          f"full {out['full']:7.2f} ms ({B / out['full']:6.1f} px/ms)  "
          f"sync {out['sync']:7.2f} ms ({B / out['sync']:6.1f} px/ms)", flush=True)
    return out


print(f"device {Device.DEFAULT}")
for b in (16384, 32768, 65536):
    try:
        run(b)
    except Exception as e:                                  # noqa: BLE001
        print(f"B={b}: {type(e).__name__}: {e}")
