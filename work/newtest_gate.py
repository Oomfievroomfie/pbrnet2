"""Which part is wrong on the game textures: the per-pixel trunk, or the image-level gate?

metalness = base(x) * gate(image statistics, hint).  Run the same image at hint 0.5 (learned gate) and
hint 1.0 (gate forced to exactly 1, so the map *is* the trunk's opinion), and print the gate the model
chooses. That separates "the pixels look like metal to it" from "the image-level scalar let it through".
"""
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "work"))
from pbrnet import descriptor as D  # noqa: E402
from pbrnet import infer as INF  # noqa: E402
from pbrnet import runs as RUN  # noqa: E402

BASE = ROOT / "copyrighted_nocommit"
TAG = sys.argv[1] if len(sys.argv) > 1 else "r33_stat9hint2"

NOMETAL = ["TX_B_N_Dark Elf_M_H01.BMP", "TX_A_Trollbone_cuirass08.BMP", "TX_Dagoth_UR.BMP",
           "tx_colony_stone02.png", "TX_C_shirtcommon_1_e.bmp", "Tx_telv_wood03.png"]
YESMETAL = ["TX_A_Steel_gauntlet.bmp", "Tx_A_Steel_shield.bmp", "TX_A_Templar_UL_greave.bmp",
            "TX_W_Saber_blade.BMP", "TX_A_Steel_joint.bmp", "Tx_A_ice minions_shield2.png"]


def to_rgb(im):
    if im.mode in ("RGBA", "LA", "P"):
        im = im.convert("RGBA")
        bg = Image.new("RGBA", im.size, (40, 40, 40, 255))
        return Image.alpha_composite(bg, im).convert("RGB")
    return im.convert("RGB")


def tensor(im):
    return torch.from_numpy(np.asarray(im, dtype=np.uint8).astype(np.float32) / 255.0).permute(2, 0, 1)


@torch.no_grad()
def probe(model, img, hint):
    """gate for this image at this hint, plus the trunk's own metalness (gate forced to 1)."""
    H, W = img.shape[-2:]
    pyr = D.build_pyramid(D.extend_img(img[None], "circular"), "circular")
    st = INF._stats(img, "circular")[None]
    ys = torch.arange(0, H, max(1, H // 8)).repeat_interleave(1)
    xs = torch.arange(0, W, max(1, W // 8)).repeat_interleave(1)
    gy, gx = torch.meshgrid(ys, xs, indexing="ij")
    d = D.sample_exact(pyr, gy.reshape(-1), gx.reshape(-1), H, W, "circular",
                       torch.full((gy.numel(),), float(hint)))
    d = torch.cat([d, D.colour_feats(d)], 1)
    x = torch.cat([d, st.expand(len(d), -1)], 1)
    g = model.gate(x)
    s9 = model.head9(x[:, 699:753])
    base = model.trunk(torch.cat([x[:, :672].clone(), x[:, 672:699], model._local(x[:, :672].clone()),
                                  s9], 1))
    base = model.head(model.out(base))[:, 2]
    return float(g.mean()), float(s9[0, 2]), float(s9[0, 5]), float(base.mean())


def main():
    torch.set_num_threads(6)
    model, cfg = RUN.load_run(TAG)
    model.eval()
    print(f"{TAG}: {cfg['model']}, {model.n_params:,} params")
    print(f"{'image':36s} {'size':>9s} {'gate@.5':>7s} {'gate@1':>7s} "
          f"{'baseM@.5':>8s} {'predMmean':>9s} {'predMsd':>7s}")

    for folder, names, kind in [("test_nometal", NOMETAL, "no metal"),
                                ("test_yesmetal", YESMETAL, "metal")]:
        print(f"\n--- {folder} ({kind}) ---")
        for name in names:
            p = BASE / folder / name
            base = to_rgb(Image.open(p))
            for size in (None, 1024):
                im = base if size is None else base.resize(
                    (round(base.width * size / max(base.size)), round(base.height * size / max(base.size))),
                    Image.BILINEAR)
                x = tensor(im)
                g05, m_mean, m_sd, b05 = probe(model, x, 0.5)
                g10, _, _, _ = probe(model, x, 1.0)
                print(f"{name[:36]:36s} {im.width:4d}x{im.height:<4d} {g05:7.3f} {g10:7.3f} "
                      f"{b05:8.3f} {m_mean:9.3f} {m_sd:7.3f}")


if __name__ == "__main__":
    main()
