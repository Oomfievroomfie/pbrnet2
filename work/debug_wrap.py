"""Where does the coarse path lose wrap equivariance for a roll that is a multiple of the stride?"""
import sys

import torch

sys.path.insert(0, ".")
from pbrnet import infer as INF
from pbrnet import runs as RUN

torch.set_num_threads(6)
model, _ = RUN.load_run("r18_convgate_noblur")
model.eval()
torch.manual_seed(0)
img = torch.rand(3, 512, 512)
roll = 256

for name, fn in (("exact", lambda im: INF.full_map(model, im, "circular")),
                 ("coarse", lambda im: INF.coarse_map(model, im, "circular", stride=2))):
    y = fn(img)
    yr = fn(torch.roll(img, roll, dims=2))
    d = (torch.roll(y, roll, dims=1) - yr).abs().max(0).values
    print(f"{name}: max |diff| {float(d.max()):.4f}  rows with diff>1e-6: "
          f"{int((d.amax(1) > 1e-6).sum())}/{d.shape[0]}  cols: {int((d.amax(0) > 1e-6).sum())}/{d.shape[1]}")
    bad = torch.nonzero(d.amax(1) > 1e-6).flatten()
    if len(bad):
        print("   first bad rows", bad[:8].tolist(), "last", bad[-4:].tolist())

# the coarse lattice itself: are the node descriptors equivariant?
from pbrnet import descriptor as D
H = W = 512
pyr = D.build_pyramid(D.extend_img(img[None], "circular"), "circular")
field, (ny, nx) = D.sampled_field(pyr, H, W, "circular", 2)
pyr2 = D.build_pyramid(D.extend_img(torch.roll(img, roll, dims=2)[None], "circular"), "circular")
field2, _ = D.sampled_field(pyr2, H, W, "circular", 2)
print("lattice nodes", ny, nx, "-> shifting by", roll // 2, "nodes")
shifted = torch.roll(field, roll // 2, dims=0)
d = (shifted - field2).abs().amax((0, 2))
print("node descriptor equivariance: max diff", float(d.max()),
      "bad nodes rows", int((d.max(1) > 1e-6).sum()), "cols", int((d.max(0) > 1e-6).sum()))
bad = torch.nonzero(d.amax(1) > 1e-6).flatten()
if len(bad):
    print("   first bad node rows", bad[:6].tolist(), "last", bad[-3:].tolist(), "of", ny)
