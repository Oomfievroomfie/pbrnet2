"""Torch side of the tinygrad GPU PoC: dump the weights, one real batch, and torch's own forward.

Writes look/newtest/poc_data.npz (git-ignored) so the tinygrad process needs no torch and sees exactly
the same numbers.
"""
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "work"))
import train as T  # noqa: E402
from pbrnet import data as DT  # noqa: E402
from pbrnet import models as M  # noqa: E402

TAG = "r48_long"
B = 1024
OUT = ROOT / "look" / "newtest" / "poc_data.npz"


def main():
    torch.set_num_threads(6)
    sd = torch.load(ROOT / "runs" / TAG / "best.pt", map_location="cpu", weights_only=True)
    splits = DT.make_splits()
    cfg = dict(blur_p=0.0, tint_p=0.5, hint_p=0.5, dihedral=True, expo=True, gate=True,
               stat_dropout=0.0, stats_scale=True, stats_aug=True, gate_cont=False)
    b = T.PoolBatcher(splits["train"], B, 0, cfg=cfg, stats=True, colour=True,
                      stathead=None, texture=False)
    x, y, _ = b.sample()
    xn = np.asarray(x, dtype=np.float32)
    yn = np.asarray(y, dtype=np.float32)
    model = M.build("descrconvgate_stat9hint2st2")
    model.load_state_dict(sd)
    model.eval()
    with torch.no_grad():
        xin = torch.from_numpy(xn)
        ref = model.predict(xin).numpy()
        gate_t = model.gate(xin).numpy().reshape(-1)
        pre = torch.cat([xin[:, :672].clone(), xin[:, 672:699],
                         model._local(xin[:, :672].clone()),
                         model.head9(xin[:, 699:753]), xin[:, 699:753]], 1)
        base_t = model.head(model.out(model.trunk(pre))).numpy()
        g54 = xin[:, 699:753]
        gin = torch.cat([g54, xin[:, 0:1], model.head9(g54)], 1)
        zh_t = torch.relu(model.g1(gin))
        g2out_t = model.g2(zh_t)
    print(f"torch: gate mean {gate_t.mean():.4f}  pre-gate metal mean {base_t[:, 2].mean():.4f}")
    print(f"torch: gate input {tuple(gin.shape)}  zh mean {zh_t.mean():.4f}  "
          f"g2out mean {g2out_t.mean():.4f}")
    payload = {"x": xn, "y": yn, "ref": ref, "gate": gate_t, "base": base_t,
               "gin": gin.numpy(), "g2out": g2out_t.numpy().reshape(-1)}
    for k, v in sd.items():
        payload[k.replace(".", "__")] = v.detach().numpy().astype(np.float32)
    np.savez(OUT, **payload)
    print(f"wrote {OUT}  batch {xn.shape}  torch metal mean {ref[:, 2].mean():.4f}  "
          f"{len(payload) - 5} tensors")


if __name__ == "__main__":
    main()
