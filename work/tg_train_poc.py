"""Proof of concept: the shipped model's training step in tinygrad on the RX 6800 (CL backend).

Uses TinyJit the way it is meant to be used: the step is jitted, warmed for three calls (two to record,
one to settle) and then timed over repeated replays with one synchronisation per call. Data enters as
Tensor arguments; the frozen statistics head and batch-norm running statistics are constants, as they are
in the checkpoint.

Reports the max |difference| against the PyTorch CPU forward on the same batch, and ms/step, against
PyTorch CPU's measured 13.2 ms for forward+backward (plus optimizer) on the same 1024 rows.
"""
import sys
import time
from pathlib import Path

import numpy as np
import torch
from tinygrad import Tensor, TinyJit
from tinygrad.nn.optim import Adam

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "work"))
import train as T  # noqa: E402
from pbrnet import data as DT  # noqa: E402
from pbrnet import models as M  # noqa: E402

TAG = "r48_long"
B = 1024
REPS = 10


def np_(x):
    return x.detach().numpy().astype(np.float32)


class TinyModel:
    def __init__(self, sd):
        def lin(pfx):
            return Tensor(np_(sd[pfx + ".weight"]).T.copy()), Tensor(np_(sd[pfx + ".bias"]))

        self.trunk = [lin(f"trunk.{i}") for i in (0, 2, 4, 6)]
        self.out = lin("out")
        self.g1 = lin("g1")
        self.g2 = lin("g2")
        self.c1 = Tensor(np_(sd["c1.weight"]).copy())
        self.c2 = Tensor(np_(sd["c2.weight"]).copy())
        self.bns = [tuple(Tensor(np_(sd[f"{k}.{f}"].reshape(-1)))
                          for f in ("weight", "bias", "running_mean", "running_var"))
                    for k in ("b1", "b2")]
        self.sh = {k: Tensor(np_(sd[f"sh_{k}"]).copy()) for k in
                   ("mu", "sd", "zmu", "w0", "b0", "w1", "b1", "w2", "b2")}
        self.shift = -0.5

    def params(self):
        out = []
        for w, b in [*self.trunk, self.out, self.g1, self.g2]:
            out += [w, b]
        return out

    @staticmethod
    def _bn(x, p, eps=1e-5):
        w, b, m, v = p
        return (x - m.reshape(1, -1, 1, 1)) / ((v.reshape(1, -1, 1, 1) + eps) ** 0.5) \
            * w.reshape(1, -1, 1, 1) + b.reshape(1, -1, 1, 1)

    def _local(self, desc):
        g = desc[:, 3:3 + 243].reshape(-1, 81, 3).permute(0, 2, 1).reshape(-1, 3, 9, 9)
        h1 = self._bn(g.conv2d(self.c1, padding=0), self.bns[0]).relu()
        h2 = self._bn(h1.conv2d(self.c2, padding=0), self.bns[1]).relu()
        c1 = h1[:, :, 3, 3]
        c2 = h2[:, :, 2, 2]
        tex = (h1 - c1.reshape(-1, c1.shape[1], 1, 1)).abs().mean(axis=(2, 3))
        gavg = h1.mean(axis=(2, 3))
        return c1.cat(c2, tex, gavg, dim=1)

    def head9(self, g):
        z = (g - self.sh["mu"]) / self.sh["sd"]
        z = (z @ self.sh["w0"].T + self.sh["b0"]).tanh()
        z = (z @ self.sh["w1"].T + self.sh["b1"]).tanh()
        z = z @ self.sh["w2"].T + self.sh["b2"] + self.sh["zmu"]
        return z[:, 0:3].sigmoid().cat(z[:, 3:9].exp(), dim=1)

    def forward(self, x):
        desc = x[:, :672].clone()
        chroma = x[:, 672:699]
        g = x[:, 699:753]
        s9 = self.head9(g)
        h = desc.cat(chroma, self._local(desc), s9, g, dim=1)
        for i, (w, b) in enumerate(self.trunk):
            h = h @ w + b
            if i < len(self.trunk) - 1:
                h = h.leaky_relu(0.1)
        pre = h @ self.out[0] + self.out[1]
        base = pre * 1.2
        base = base.sigmoid() * 1.2 - 0.1                 # the head: 1.2*sigmoid(x) - 0.1
        zh = (g.cat(s9, dim=1) @ self.g1[0].T + self.g1[1]).relu()
        level = (zh @ self.g2[0].T + self.g2[1] + self.shift).sigmoid()
        metal = (base[:, 2:3] * level).clip(0, 1)
        return base[:, 0:2].cat(metal, dim=1).clip(0, 1)


def main():
    torch.set_num_threads(6)
    sd = torch.load(ROOT / "runs" / TAG / "best.pt", map_location="cpu", weights_only=True)
    model = TinyModel(sd)
    splits = DT.make_splits()
    cfg = dict(blur_p=0.0, tint_p=0.5, hint_p=0.5, dihedral=True, expo=True, gate=True,
               stat_dropout=0.0, stats_scale=True, stats_aug=True, gate_cont=False)
    b = T.PoolBatcher(splits["train"], B, 0, cfg=cfg, stats=True, colour=True,
                      stathead=None, texture=False)
    xh, yh, _ = b.sample()
    xn = np.asarray(xh, dtype=np.float32)
    yn = np.asarray(yh, dtype=np.float32)

    tm = M.build("descrconvgate_stat9hint2st2")
    tm.load_state_dict(sd)
    tm.eval()
    with torch.no_grad():
        ref = np_(tm.predict(torch.from_numpy(xn)))

    x = Tensor(xn)
    y = Tensor(yn)
    got = model.forward(x).numpy()
    print(f"batch {xn.shape}: max|diff| vs PyTorch forward {np.abs(got - ref).max():.2e}")
    for c, name in enumerate(("rough", "ao", "metal")):
        print(f"  {name:6s} mean {got[:, c].mean():.4f} (torch {ref[:, c].mean():.4f})  "
              f"max|diff| {np.abs(got[:, c] - ref[:, c]).max():.2e}")

    params = model.params()
    opt = Adam(params, lr=3e-3)

    def train_step(x, y):
        out = model.forward(x)
        d = (out - y).abs()
        loss = (d * 0.1).where(d < 0.1, d - 0.05).mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
        return loss

    jitted = TinyJit(train_step)
    for _ in range(3):                                   # eager, record, settle
        loss0 = jitted(x, y).realize()
    t0 = time.perf_counter()
    for _ in range(REPS):
        last = jitted(x, y).realize()
    dt = (time.perf_counter() - t0) / REPS
    print(f"tinygrad + TinyJit step (fwd+bwd+Adam, {B} rows): {dt * 1e3:.1f} ms   "
          f"loss {last.item():.4f}")
    print("torch CPU reference: 13.2 ms fwd+bwd (+opt), 10.8 ms batch construction, 23.9 ms per step")


if __name__ == "__main__":
    main()
