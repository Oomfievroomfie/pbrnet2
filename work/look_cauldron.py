import numpy as np
from PIL import Image

from pbrnet import data as DT

sets = {s["set"]: s for s in DT.load_sets()}
e = sets["AA3_cauldron"]
alb, rough, ao, metal = DT.load_arrays(e)
H, W = rough.shape
print("size", W, H)
for name, a in (("albedo", alb), ("rough", rough), ("ao", ao), ("metal", metal)):
    a = a.astype(np.float32) / 255.0
    print(
        f"{name:7s} corners TL={a[:16, :16].mean():.3f} TR={a[:16, -16:].mean():.3f} "
        f"BL={a[-16:, :16].mean():.3f} BR={a[-16:, -16:].mean():.3f} "
        f"centre={a[H//2-32:H//2+32, W//2-32:W//2+32].mean():.3f} "
        f"min={a.min():.3f} max={a.max():.3f} mean={a.mean():.3f}"
    )
print()
print("row profiles of albedo luminance (every 32 px, mean over that row block):")
lum = (alb.astype(np.float32) / 255.0 * np.array([0.2126, 0.7152, 0.0722])).sum(-1)
for y in range(0, H, 32):
    block = lum[y : y + 32]
    print(f"  y={y:4d}  left={block[:, :32].mean():.3f}  mid={block[:, W//2-16:W//2+16].mean():.3f}  right={block[:, -32:].mean():.3f}")

# save an enlarged 128x128 crop of the top-left corner and of the centre
Image.fromarray(alb[:128, :128]).resize((512, 512), Image.NEAREST).save("corner_albedo.png")
Image.fromarray(alb[H // 2 - 64 : H // 2 + 64, W // 2 - 64 : W // 2 + 64]).resize((512, 512), Image.NEAREST).save("centre_albedo.png")
Image.fromarray(metal).save("metal_gt.png")
print("wrote corner_albedo.png centre_albedo.png metal_gt.png")
