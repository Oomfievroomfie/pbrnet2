"""Cheap shape/param check for the stat-into-trunk variant, before any training."""
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "work"))
from pbrnet import models as M  # noqa: E402

x = torch.zeros(4, 753)
for name, want in [("descrconvgate_stat9hint2", 186440), ("descrconvgate_stat9hint2st", None)]:
    m = M.build(name)
    y = m(x)
    print(f"{name}: {m.n_params:,} params, out {tuple(y.shape)}, "
          f"base mean {m.last_base.mean().item():.4f}, gate mean {m.last_gate.mean().item():.4f}")
    if want is not None:
        assert m.n_params == want, (m.n_params, want)
assert M.build("descrconvgate_stat9hint2st").n_params - 186440 == 54 * 192, "trunk input width"
print("ok")
