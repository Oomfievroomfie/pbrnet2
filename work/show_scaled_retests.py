import sys

sys.path.insert(0, ".")
from pbrnet.models import REGISTRY

for n in ("descrconvgate_scaled", "descrconvgategate_scaled", "descrtex_scaled", "descrglobal"):
    m = REGISTRY[n]()
    print(f"{n:26s} params {sum(p.numel() for p in m.parameters()):7d}  out_act {m.out_act:8s} "
          f"stats {getattr(m, 'needs_stats', False)}  tex {getattr(m, 'needs_texture', False)}")
