import json
from pathlib import Path

for tag in ["r46_expo", "r48_long"]:
    d = json.loads((Path("runs") / tag / "curve.json").read_text())
    print(f"{tag}: {len(d)} evaluation points, {d[-1]['px']/1e6:.1f}M px, "
          f"best mon MSE {min(r['mse_all'] for r in d):.5f} at step "
          f"{min(d, key=lambda r: r['mse_all'])['step']}")
    for r in d[-6:]:
        print(f"   step {r['step']:6d}  {r['px']/1e6:5.1f}M  monMSE {r['mse_all']:.5f}  "
              f"loss {r['loss']:.4f}")
