import sys

sys.path.insert(0, ".")
from pbrnet.models import REGISTRY

for n in ("baseline", "base_nohint", "base_wide", "base_noaffine", "descrnet"):
    m = REGISTRY[n]()
    widths = [layer.out_features for layer in m.trunk if hasattr(layer, "out_features")]
    print(f"{n:14s} params {sum(p.numel() for p in m.parameters()):7d}  "
          f"affine {m.affine is not None}  hint {m.use_hint}  hidden {widths}")
