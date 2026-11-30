"""Which image-level rule should multiply the trunk's metalness? Measured from r43's own maps.

The trunk's opinion `base` is fixed for r43 (metalness at hint 1 = base exactly, because the override sets
the gate to 1 there). So the metalness mean of a texture under a different level rule L is just
mean(base) * L, which I can evaluate for every candidate rule without training anything:

  A  L = learned gate (what r43 ships)
  B  L = the nine-statistics head's metalness mean (frozen regression on the same 54 numbers)
  C  L = min(gate, s9 mean)
  D  L = (gate + s9 mean) / 2
  E  L = gate * s9 mean / max(s9 mean, gate)  == min, kept for clarity that it is not new

Scored on: the 384 training materials against their true metalness mean, and the 42 external textures
against the operator's masks. Nothing here is training data from the external set; it is scoring only.
"""
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "work"))
from build_stats import stats_from_image  # noqa: E402
from pbrnet import data as DT  # noqa: E402
from pbrnet import infer as INF  # noqa: E402
from pbrnet import runs as RUN  # noqa: E402

TAG = sys.argv[1] if len(sys.argv) > 1 else "r43_ship"
EXT = ROOT / "copyrighted_nocommit"


def to_rgb(im):
    if im.mode in ("RGBA", "LA", "P"):
        im = im.convert("RGBA")
        bg = Image.new("RGBA", im.size, (40, 40, 40, 255))
        return Image.alpha_composite(bg, im).convert("RGB")
    return im.convert("RGB")


def gate_and_s9(model, g54, hint=0.5):
    x = torch.zeros(1, 753)
    x[0, 0] = hint
    x[0, 699:753] = torch.from_numpy(np.asarray(g54, dtype=np.float32))
    with torch.no_grad():
        return float(model.gate(x)[0, 0]), float(model.head9(x[:, 699:753])[0, 2])


def rules(gate, s9):
    return {"A gate": gate, "B s9": s9, "C min": min(gate, s9), "D mean": 0.5 * (gate + s9)}


def main():
    torch.set_num_threads(6)
    model, _ = RUN.load_run(TAG)
    model.eval()
    gstats = np.load(ROOT / "data" / "gstats.npy")
    sets = DT.load_sets()
    truth = []
    for e in sets:
        _, _, _, m = DT.load_arrays(e)
        truth.append(float((m > 127).mean()))
    truth = np.array(truth)

    print(f"{TAG}: 384 training materials, level rule compared against the true metalness mean")
    gates = np.zeros(len(sets))
    s9s = np.zeros(len(sets))
    for i in range(len(sets)):
        gates[i], s9s[i] = gate_and_s9(model, gstats[i])
    print(f"  {'rule':8s} {'corr':>6s} {'MAE':>7s} {'mean':>6s}")
    for name, f in [("A gate", lambda g, s: g), ("B s9", lambda g, s: s),
                    ("C min", min), ("D mean", lambda g, s: 0.5 * (g + s))]:
        v = np.array([f(gates[i], s9s[i]) for i in range(len(sets))])
        print(f"  {name:8s} {np.corrcoef(v, truth)[0, 1]:+6.3f} {np.abs(v - truth).mean():7.4f} "
              f"{v.mean():6.3f}")

    print(f"\nexternal textures: mean predicted metalness under each rule "
          f"(base measured from the model, level from the rule)")
    rows = []
    for folder in ["test_nometal", "test_yesmetal"]:
        for p in sorted((EXT / folder).iterdir()):
            if "_XX_metalhint" in p.name or not p.is_file():
                continue
            im = to_rgb(Image.open(p))
            a = np.asarray(im, dtype=np.float32)[None].transpose(0, 3, 1, 2) / 255.0
            g54 = stats_from_image(torch.from_numpy(a)).numpy()[0]
            gate, s9 = gate_and_s9(model, g54)
            x = torch.from_numpy(np.asarray(im, dtype=np.uint8).astype(np.float32) / 255.0).permute(2, 0, 1)
            with torch.no_grad():
                base = float(INF.full_map(model, x, mode="circular", tile=1024, hint=1.0)[2].mean())
            hp = [q for q in (EXT / folder).iterdir()
                  if q.name.startswith(p.stem + "_XX_metalhint")]
            mask = None
            if hp:
                mask = np.asarray(Image.open(hp[0]).convert("L").resize(im.size, Image.NEAREST),
                                  dtype=np.float32) / 255.0
            rows.append(dict(name=p.name, folder=folder, base=base, gate=gate, s9=s9, mask=mask))

    hdr = f"  {'texture':36s} {'base':>5s} {'gate':>5s} {'s9':>5s}"
    for name in ["A gate", "B s9", "C min", "D mean"]:
        hdr += f" {name:>7s}"
    print(hdr + "   truth")
    for r in rows:
        line = (f"  {r['name'][:36]:36s} {r['base']:5.2f} {r['gate']:5.2f} {r['s9']:5.2f}")
        for name, f in [("A", lambda g, s: g), ("B", lambda g, s: s), ("C", min),
                        ("D", lambda g, s: 0.5 * (g + s))]:
            line += f" {r['base'] * f(r['gate'], r['s9']):7.3f}"
        line += f"   {0.0 if r['mask'] is None else float(r['mask'].mean()):.3f}"
        print(line)

    print(f"\n  aggregate:")
    for name, f in [("A gate", lambda g, s: g), ("B s9", lambda g, s: s), ("C min", min),
                    ("D mean", lambda g, s: 0.5 * (g + s))]:
        nm = np.mean([r["base"] * f(r["gate"], r["s9"]) for r in rows if r["folder"] == "test_nometal"])
        ym = np.mean([r["base"] * f(r["gate"], r["s9"]) for r in rows if r["folder"] == "test_yesmetal"])
        print(f"  {name:8s} no-metal folder mean {nm:.3f}   real-metal folder mean {ym:.3f}")


if __name__ == "__main__":
    main()
