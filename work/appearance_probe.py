"""Do the external false-metal failures track brightness? (appearance prior, not material identity)

For each copyrighted_nocommit no-metal image: the model's metalness level at the default hint, unchanged and
under a pure brightness change of the same pixels (x0.5, x1.5, gamma 1.6). Same material, same structure,
same texture - only luminance moves. If the level follows luminance, the failure is a brightness prior and
the cure is not "more materials" but examples that break the brightness-metalness correlation.

Evaluate-only: nothing here is trained on and no imagery is written.
"""
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "work"))
from pbrnet import infer as INF  # noqa: E402
from pbrnet import runs as RUN  # noqa: E402

BASE = ROOT / "copyrighted_nocommit" / "test_nometal"


def to_rgb(im):
    if im.mode in ("RGBA", "LA", "P"):
        im = im.convert("RGBA")
        bg = Image.new("RGBA", im.size, (40, 40, 40, 255))
        return Image.alpha_composite(bg, im).convert("RGB")
    return im.convert("RGB")


def metal(model, x, hint=0.5):
    return INF.full_map(model, x, mode="circular", tile=1024, hint=hint)[2].numpy()


def main():
    tag = sys.argv[1] if len(sys.argv) > 1 else "r51_1b"
    torch.set_num_threads(6)
    model, cfg = RUN.load_run(tag, which="best")
    model.eval()
    print(f"{tag} ({cfg['model']}): metalness level at hint 0.5, same texture under brightness changes")
    print(f"  {'image':34s} {'as-is':>7s} {'x0.5':>7s} {'x1.5':>7s} {'gamma1.6':>8s}")
    rows = []
    for p in sorted(q for q in BASE.iterdir() if q.is_file()):
        im = to_rgb(Image.open(p))
        a = np.asarray(im, dtype=np.float32) / 255.0
        keep = {}
        for name, arr in (("as-is", a), ("x0.5", a * 0.5), ("x1.5", np.clip(a * 1.5, 0, 1)),
                          ("gamma1.6", a ** 1.6)):
            x = torch.from_numpy(np.ascontiguousarray(arr)).permute(2, 0, 1)
            keep[name] = float(metal(model, x).mean())
        rows.append((p.name, keep))
        print(f"  {p.name[:34]:34s} {keep['as-is']:7.3f} {keep['x0.5']:7.3f} {keep['x1.5']:7.3f} "
              f"{keep['gamma1.6']:8.3f}")
    base = np.array([k["as-is"] for _, k in rows])
    for name in ("x0.5", "x1.5", "gamma1.6"):
        v = np.array([k[name] for _, k in rows])
        print(f"  mean over images: as-is {base.mean():.3f}  {name} {v.mean():.3f}  "
              f"corr(as-is, {name}) {np.corrcoef(base, v)[0, 1]:+.3f}")
    dark = np.array([k["x0.5"] for _, k in rows])
    print(f"  false metal falls by {100 * (1 - dark.mean() / max(base.mean(), 1e-9)):.0f}% when the same "
          f"textures are halved in brightness, with no other change")


if __name__ == "__main__":
    main()
