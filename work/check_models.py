import torch
from pbrnet import models

torch.manual_seed(0)
for name, cls in models.REGISTRY.items():
    if name == "baseline":
        m = cls()
        print(f"{name:10s} params={m.n_params:,}")
        continue
    m = cls()
    m.eval()
    x = torch.rand(2, 3, 96, 96)
    with torch.no_grad():
        y = m(x)
        yy = m(torch.rand(2, 3, 37, 53))
    print(
        f"{name:10s} params={m.n_params:,}  radius={m.radius}  out={tuple(y.shape)} "
        f"odd={tuple(yy.shape)} range=[{y.min():.3f},{y.max():.3f}]"
    )
