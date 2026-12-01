"""Which part of the jitted training step is slow on the GPU?

Builds jitted variants that each do one more stage than the last, so the cost of every stage is visible:
gather -> augmentation -> chroma -> statistics -> model forward -> backward+adam.
"""
import sys
import time
from pathlib import Path

import numpy as np
from tinygrad import Device, Tensor, TinyJit
from tinygrad.helpers import Context

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "work"))
import tg_train as TT  # noqa: E402

B = 1024
REPS = 20


def timeit(label, fn):
    fn()
    fn()
    t0 = time.perf_counter()
    for _ in range(REPS):
        fn()
    ms = (time.perf_counter() - t0) / REPS * 1e3
    print(f"  {label:44s} {ms:8.2f} ms")
    return ms


def main():
    print(f"device {Device.DEFAULT}, B={B}")
    a = type("A", (), dict(tag="p", model="descrconvgate_stat9hint2st2", init="fresh",
                           budget=1e5, bs_pixels=B, lr=3e-3, lr_min=1e-4, warmup=0.05,
                           weighted=True, gate_lambda=1.0, expo=True, stats_scale=True,
                           stats_aug=True, tint_p=0.5, hint_p=0.5, seed=0, n_monitors=2,
                           lr_buckets=1, selftest=False))()
    data = TT.GPUData("train", True, True, True)
    rng = np.random.default_rng(0)
    sel = data.draw(B, rng)
    k, tint, gain, gmask, gam, hmask = data.picks(B, rng, [np.arange(669, dtype=np.int32)], 0.5, 0.5, True)
    sel_t, tint_t = Tensor(sel.astype(np.int32)), Tensor(tint)
    gain_t, gmask_t = Tensor(gain), Tensor(gmask)
    gam_t, hmask_t = Tensor(gam), Tensor(hmask)
    perm_t = Tensor(np.arange(669, dtype=np.int32)).realize()
    zero = data.zero_idx

    d = data.desc[sel_t].float()

    @TinyJit
    def s_gather(sel):
        return data.desc[sel].float().sum()

    @TinyJit
    def s_aug(sel, tint, gain, gmask, gam, hmask, perm):
        x, y, gt = TT.build_batch(data, sel, 0, tint, gain, gmask, gam, hmask, [perm], zero, B)
        return x.sum()

    @TinyJit
    def s_gather_only(sel):
        return data.desc[sel].float()[:, 3:].sum()

    sd = {k2: v.detach().numpy().astype(np.float32)
          for k2, v in __import__("torch").load(ROOT / "runs" / "r48_long" / "best.pt",
                                                map_location="cpu", weights_only=True).items()}
    model = TT.GPUModel(sd)

    @TinyJit
    def s_forward(sel, tint, gain, gmask, gam, hmask, perm):
        x, y, gt = TT.build_batch(data, sel, 0, tint, gain, gmask, gam, hmask, [perm], zero, B)
        out, level = model.forward(x)
        return out.sum()

    x_np = np.zeros((B, 753), np.float32)
    x_t = Tensor(x_np).realize()

    @TinyJit
    def s_model_only(x):
        out, level = model.forward(x)
        return out.sum()

    t0 = time.perf_counter()
    for _ in range(REPS):
        s_gather(sel_t).realize()
    print(f"  {'gather+float+sum':44s} {(time.perf_counter() - t0) / REPS * 1e3:8.2f} ms")

    timeit("build_batch (gather+aug+chroma+stats)", lambda: s_aug(
        sel_t, tint_t, gain_t, gmask_t, gam_t, hmask_t, perm_t).realize())
    timeit("forward only (fixed input)", lambda: s_model_only(x_t).realize())
    timeit("build_batch + forward", lambda: s_forward(
        sel_t, tint_t, gain_t, gmask_t, gam_t, hmask_t, perm_t).realize())


if __name__ == "__main__":
    main()
