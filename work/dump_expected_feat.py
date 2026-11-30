"""Dump the exact feature vector PyTorch produces for one pixel, for the kernel test."""
import json
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "work"))
from pbrnet import data as DT  # noqa: E402
from pbrnet import descriptor as D  # noqa: E402
from pbrnet import runs as RUN  # noqa: E402

TAG, TEX, SIZE = "r33_stat9hint2", "AA3_cauldron", 96
PX = int(sys.argv[1]) if len(sys.argv) > 1 else 40
PY = int(sys.argv[2]) if len(sys.argv) > 2 else 30
OUT = ROOT / "web" / "_test"
sets = {e["set"]: e for e in DT.load_sets()}
alb, *_ = DT.load_arrays(sets[TEX])
H, W = alb.shape[:2]
y0, x0 = (H - SIZE) // 2, (W - SIZE) // 2
crop = alb[y0:y0 + SIZE, x0:x0 + SIZE]
img = torch.from_numpy(crop.astype("float32") / 255.0).permute(2, 0, 1)
model, _ = RUN.load_run(TAG)
model.eval()

pyr = D.build_pyramid(D.extend_img(img[None], "circular"), "circular")
desc = D.sample_exact(pyr, torch.tensor([PY]), torch.tensor([PX]), SIZE, SIZE, "circular",
                      torch.tensor([0.5]))
with torch.no_grad():
    chroma = D.colour_feats(desc)
    local = model._local(desc)
feat = torch.cat([desc, chroma, local], 1).numpy()[0]
json.dump({"px": PX, "py": PY, "feat": feat.round(6).tolist()},
          open(OUT / "expected_feat.json", "w"))
print(f"wrote expected_feat.json for pixel ({PX},{PY}); desc[3:6] {feat[3:6].round(4)} "
      f"chroma[0:3] {feat[672:675].round(4)} local[0:3] {feat[699:702].round(4)}")
