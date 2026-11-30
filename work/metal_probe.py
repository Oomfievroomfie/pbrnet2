"""Fast probe for the metalness question, for A/B tests at a partial training budget.

Two things, both small enough to run after every short arm (~1 min):

  in-distribution  a fixed subset of training materials, prediced on a centre crop with each
                   material's own cached statistics. Reports gate histogram, corr(pre-gate metalness
                   mean, truth mean), IoU of the gated and pre-gate masks on mixed materials.
  external         a fixed subset of copyrighted_nocommit/ (never trained on): false metal on the
                   no-metal textures, missed metal on the steel ones, at native size and upscaled.

`--selftest` asserts the semantics on two materials first (channel, statistics source, gate range), so a
wrong harness costs seconds instead of a full pass.
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "work"))
from pbrnet import data as DT  # noqa: E402
from pbrnet import infer as INF  # noqa: E402
from pbrnet import runs as RUN  # noqa: E402
from pbrnet import statpredict as SP  # noqa: E402

EXT = ROOT / "copyrighted_nocommit"
NOMETAL_EXT = ["TX_B_N_Dark Elf_M_H01.BMP", "TX_A_Trollbone_cuirass08.BMP", "TX_Dagoth_UR.BMP",
               "tx_colony_stone02.png", "TX_C_shirtcommon_1_e.bmp", "Tx_telv_wood03.png",
               "TX_Guar_Limb.png", "Tx_BM_rock_snow_01a.png"]
YESMETAL_EXT = ["TX_A_Steel_gauntlet.bmp", "Tx_A_Steel_shield.bmp", "TX_A_Templar_UL_greave.bmp",
                "TX_W_Saber_blade.BMP", "Tx_A_ice minions_shield2.png"]
CROP = 224


def iou(a, b):
    union = np.logical_or(a, b).sum()
    return float(np.logical_and(a, b).sum()) / float(union) if union else float("nan")


def corr(a, b):
    return float(np.corrcoef(a, b)[0, 1]) if len(a) > 2 else float("nan")


def to_rgb(im):
    if im.mode in ("RGBA", "LA", "P"):
        im = im.convert("RGBA")
        bg = Image.new("RGBA", im.size, (40, 40, 40, 255))
        return Image.alpha_composite(bg, im).convert("RGB")
    return im.convert("RGB")


class Probe:
    def __init__(self, tag, which="best"):
        self.model, self.cfg = RUN.load_run(tag, which=which)
        self.model.eval()
        self.stats = np.load(ROOT / "data" / "gstats.npy")
        self.sets = DT.load_sets()
        self.by_name = {e["set"]: i for i, e in enumerate(self.sets)}
        self.mixed = self._pick_mixed()

    def _pick_mixed(self, n=12):
        """A fixed spread of materials whose truth metal mask is mixed, plus a no-metal control."""
        cand = []
        for i, e in enumerate(self.sets):
            _, _, _, metal = DT.load_arrays(e)
            H, W = metal.shape
            s = min(CROP, H, W)
            y0, x0 = (H - s) // 2, (W - s) // 2
            frac = float((metal[y0:y0 + s, x0:x0 + s] > 127).mean())
            cand.append((i, frac))
        mixed = [i for i, f in cand if 0.05 < f < 0.95]
        nom = [i for i, f in cand if f <= 0.02]
        step_m = max(1, len(mixed) // n)
        step_n = max(1, len(nom) // n)
        return mixed[::step_m][:n], nom[::step_n][:n]

    def material(self, i, size=CROP):
        e = self.sets[i]
        alb, rough, ao, metal = DT.load_arrays(e)
        H, W = metal.shape
        s = min(size, H, W)
        y0, x0 = (H - s) // 2, (W - s) // 2
        img = torch.from_numpy(alb[y0:y0 + s, x0:x0 + s].astype(np.float32) / 255.0).permute(2, 0, 1)
        stats = torch.from_numpy(self.stats[i])[None]
        with torch.no_grad():
            m05 = SP.predict_with_stats(self.model, img, stats, hint=0.5)
            m10 = SP.predict_with_stats(self.model, img, stats, hint=1.0)
            gate = SP.gate_with_stats(self.model, img, stats, hint=0.5)
        assert m05.shape == (3, s, s), m05.shape
        assert torch.isfinite(m05).all() and torch.isfinite(m10).all()
        gt = metal[y0:y0 + s, x0:x0 + s].astype(np.float32) / 255.0
        return dict(frac=float((gt > 0.5).mean()), pred=float(m05[2].mean()),
                    base=float(m10[2].mean()), gate=gate,
                    iou=iou(m05[2].numpy() > 0.5, gt > 0.5),
                    base_iou=iou(m10[2].numpy() > 0.5, gt > 0.5),
                    mae=float(np.abs(m05[2].numpy() - gt).mean()))

    def external(self, name, folder, size=None):
        p = EXT / folder / name
        im = to_rgb(Image.open(p))
        if size:
            k = size / max(im.size)
            im = im.resize((round(im.width * k), round(im.height * k)), Image.BILINEAR)
        x = torch.from_numpy(np.asarray(im, dtype=np.uint8).astype(np.float32) / 255.0).permute(2, 0, 1)
        with torch.no_grad():
            m05 = INF.full_map(self.model, x, mode="circular", tile=1024, hint=0.5)[2].numpy()
            m10 = INF.full_map(self.model, x, mode="circular", tile=1024, hint=1.0)[2].numpy()
        hp = [q for q in (EXT / folder).iterdir() if q.name.startswith(Path(name).stem + "_XX_metalhint")]
        mask = (np.asarray(Image.open(hp[0]).convert("L").resize(im.size, Image.NEAREST),
                           dtype=np.float32) / 255.0) if hp else None
        return m05, m10, mask


def selftest(probe):
    bad = 0

    def check(ok, what):
        nonlocal bad
        print(("  ok   " if ok else "  FAIL ") + what)
        if not ok:
            bad += 1

    nm = probe.by_name["Fabric075#1K"]
    r = probe.material(nm)
    print(f"  Fabric075#1K: truth {r['frac']:.3f} pred {r['pred']:.3f} base {r['base']:.3f} gate {r['gate']:.3f}")
    check(r["pred"] < 0.1, f"no-metal material: gated metalness ~0 ({r['pred']:.3f})")
    check(r["gate"] < 0.2, f"no-metal material: gate closed ({r['gate']:.3f})")
    ch = probe.by_name["Chainmail003#1K"]
    r = probe.material(ch)
    print(f"  Chainmail003#1K: truth {r['frac']:.3f} pred {r['pred']:.3f} base {r['base']:.3f} "
          f"gate {r['gate']:.3f} iou {r['iou']:.3f}")
    check(r["gate"] > 0.8, f"metal material: gate open ({r['gate']:.3f})")
    check(r["iou"] > 0.4, f"metal material: mask has structure (iou {r['iou']:.3f})")
    m05, m10, mask = probe.external(YESMETAL_EXT[1], "test_yesmetal")
    check(mask is not None and m05.shape == mask.shape,
          f"external hint aligns with the prediction ({m05.shape} vs {None if mask is None else mask.shape})")
    print(f"selftest: {bad} failures")
    return bad


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("tag")
    ap.add_argument("--which", default="best")
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--label", default="")
    a = ap.parse_args()

    torch.set_num_threads(6)
    probe = Probe(a.tag, a.which)
    label = a.label or a.tag
    print(f"{label}: {probe.cfg['model']}, {probe.model.n_params:,} params, {a.which}")
    if a.selftest:
        return 1 if selftest(probe) else 0

    mixed, nom = probe.mixed
    rows = [probe.material(i) for i in mixed]
    frac = np.array([r["frac"] for r in rows])
    pred = np.array([r["pred"] for r in rows])
    base = np.array([r["base"] for r in rows])
    gate = np.array([r["gate"] for r in rows])
    ious = np.array([r["iou"] for r in rows])
    bious = np.array([r["base_iou"] for r in rows])
    nomrows = [probe.material(i) for i in nom]
    gate_all = gate.tolist() + [r["gate"] for r in nomrows]
    gate_all = np.array(gate_all)

    print(f"\nIN-DISTRIBUTION  {len(mixed)} mixed materials + {len(nom)} no-metal")
    print(f"  corr(pred mean, truth mean)  {corr(pred, frac):.3f}   "
          f"corr(base mean, truth mean)  {corr(base, frac):.3f}")
    print(f"  IoU gated {ious.mean():.3f} (median {np.median(ious):.3f})   "
          f"IoU pre-gate {bious.mean():.3f} (median {np.median(bious):.3f})   "
          f"constant {frac.mean():.3f}")
    print(f"  pred {pred.mean():.3f} vs truth {frac.mean():.3f};  "
          f"no-metal pred {np.mean([r['pred'] for r in nomrows]):.4f}  "
          f"base {np.mean([r['base'] for r in nomrows]):.3f}")
    print(f"  gate: closed {int((gate_all < 0.1).sum())}  open {int((gate_all > 0.9).sum())}  "
          f"between {int(((gate_all >= 0.1) & (gate_all <= 0.9)).sum())}  of {len(gate_all)}")

    nm_vals, nm_gates = [], []
    for name in NOMETAL_EXT:
        m05, _, _ = probe.external(name, "test_nometal")
        nm_vals.append(m05.mean())
        nm_gates.append(float((m05 > 0.5).mean()))
    ym_native, ym_up, ym_iou = [], [], []
    for name in YESMETAL_EXT:
        m05, m10, mask = probe.external(name, "test_yesmetal")
        ym_native.append(m05.mean())
        if mask is not None:
            ym_iou.append(iou(m05 > 0.5, mask > 0.5))
        m05u, _, _ = probe.external(name, "test_yesmetal", 512)
        ym_up.append(m05u.mean())
    print(f"\nEXTERNAL  {len(NOMETAL_EXT)} no-metal, {len(YESMETAL_EXT)} steel")
    print(f"  no-metal mean metalness {np.mean(nm_vals):.3f}  (frac>0.5 {np.mean(nm_gates):.3f})")
    print(f"  steel native {np.mean(ym_native):.3f}   steel at 512 {np.mean(ym_up):.3f}   "
          f"IoU {np.nanmean(ym_iou):.3f}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
