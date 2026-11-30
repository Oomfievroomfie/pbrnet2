import json
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "work"))
from pbrnet import data as DT  # noqa: E402
from pbrnet import descriptor as D  # noqa: E402

print("ZERO_SLOT", D.ZERO_SLOT)
for k, (dy, dx) in enumerate(D.OFFSETS):
    print(f"level {k}: {len(dy)} offsets, first {int(dy[0])},{int(dx[0])}  "
          f"index of (0,0) = {int((dy == 0) & (dx == 0)).__index__() if False else 0}", end="")
    z = [i for i in range(len(dy)) if dy[i] == 0 and dx[i] == 0]
    print(f" -> {z}")

TEX, SIZE, PX, PY = "AA3_cauldron", 96, 40, 30
sets = {e["set"]: e for e in DT.load_sets()}
alb, *_ = DT.load_arrays(sets[TEX])
H, W = alb.shape[:2]
y0, x0 = (H - SIZE) // 2, (W - SIZE) // 2
crop = alb[y0:y0 + SIZE, x0:x0 + SIZE]
img = torch.from_numpy(crop.astype("float32") / 255.0)
pyr = D.build_pyramid(D.extend_img(img[None], "circular"), "circular")
desc = D.sample_exact(pyr, torch.tensor([PY]), torch.tensor([PX]), SIZE, SIZE, "circular",
                      torch.tensor([0.5])).numpy()[0]
print("\ndesc slots 0..5 (hint then samples):", desc[:6].round(4))
print("desc at slot 40 (index 123):", desc[123:126].round(4))
print("colour_feats:", D.colour_feats(torch.from_numpy(desc[None])).numpy()[0][:9].round(4))
print("centre pixel value:", (crop[PY, PX].astype('float32') / 255).round(4))
