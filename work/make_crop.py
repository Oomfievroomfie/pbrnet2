"""Extract a larger crop as raw RGBA for the performance test."""
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "work"))
from pbrnet import data as DT  # noqa: E402

SIZE = int(sys.argv[1]) if len(sys.argv) > 1 else 512
sets = {e["set"]: e for e in DT.load_sets()}
alb, *_ = DT.load_arrays(sets["AA3_cauldron"])
H, W = alb.shape[:2]
s = min(SIZE, H, W)
y0, x0 = (H - s) // 2, (W - s) // 2
crop = alb[y0:y0 + s, x0:x0 + s]
rgba = np.concatenate([crop, np.full((s, s, 1), 255, np.uint8)], 2)
out = ROOT / "web" / "_test" / f"crop_{s}.rgba"
out.write_bytes(rgba.tobytes())
print(f"wrote {out} ({s}x{s})")
