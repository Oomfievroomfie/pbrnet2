"""Generate a self-contained web frontend for a trained model.

Emits one HTML file with the weights embedded, plus (optionally) the JS core as a module so the same
code can be executed in node and compared against PyTorch - a browser is not a test harness, and the
numeric agreement of the whole pipeline is what matters.

Everything the shippable model does is reproduced here, in this order:
  extended image (wrap or replicate) -> eight half-size decimation arrays -> per-pixel descriptor
  (3 hint slots + 223 samples) -> chroma (27) -> whole-image statistics (54) -> nine statistics from
  the statistics head -> local operator over the 9x9 grid (48) -> trunk 756->192->128->64->64->3
  -> scaled sigmoid (1.2*sigmoid(x)-0.1) -> metalness gate (image statistics + hint + the nine
  statistics, with the manual override) -> clamp to [0, 1].

Usage:
  python work/gen_web.py --run runs/r33_stat9hint2 --out web/pbr_infer_stat9hint2.html
"""
import argparse
import base64
import json
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "work"))
from pbrnet import descriptor as D  # noqa: E402
from pbrnet import runs as RUN  # noqa: E402


def b64(a):
    return base64.b64encode(np.ascontiguousarray(a, dtype=np.float32).tobytes()).decode()


def lin(layer):
    return {"w": b64(layer.weight.detach().numpy()), "b": b64(layer.bias.detach().numpy())}


def bn(layer):
    return {
        "w": b64(layer.weight.detach().numpy()),
        "b": b64(layer.bias.detach().numpy()),
        "m": b64(layer.running_mean.detach().numpy()),
        "v": b64(layer.running_var.detach().numpy()),
        "eps": float(layer.eps),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default="runs/r33_stat9hint2")
    ap.add_argument("--which", choices=("best", "last", "best_mae"), default="best")
    ap.add_argument("--ckpt", default=None,
                    help="explicit checkpoint path, for a state that is neither best.pt nor last.pt "
                         "(e.g. runs/<tag>/mon_25762.pt); --run still supplies the config and the tag")
    ap.add_argument("--out", default="web/pbr_infer_stat9hint2.html")
    ap.add_argument("--wasm", default="web/pbr_kernels.wasm")
    ap.add_argument("--template", default="web/template.html")
    ap.add_argument("--emit-core", default=None, help="also write the JS core as a .mjs module")
    a = ap.parse_args()

    tag = Path(a.run).name
    if a.ckpt:
        # a state that is not one of the run's named checkpoints: the config still comes from the run
        cfg = json.loads((ROOT / a.run / "config.json").read_text())
        state = torch.load(ROOT / a.ckpt if not Path(a.ckpt).is_absolute() else a.ckpt,
                           map_location="cpu", weights_only=True)
        model = RUN.build(cfg, state)
        model.load_state_dict(state)
        model.eval()
        tag = f"{tag}_{Path(a.ckpt).stem}"
    else:
        model, cfg = RUN.load_run(tag, a.which)
    model.eval()
    sd = model.state_dict()

    trunk = [lin(m) for m in model.trunk if isinstance(m, torch.nn.Linear)]
    assert len(trunk) == 4, len(trunk)
    # The per-set summary the model consumes. Two forms exist in this study: the 54-number whole-image
    # statistics (moments, rc52_cat and everything before it) and the 8x8x3 = 192-value box thumbnail
    # (values, th8_ship and after). The page computes whichever the checkpoint was trained with.
    thumb_dim = int(getattr(model, "thumb_dim", 0))
    sum_dim = thumb_dim if thumb_dim else 54
    sum_kind = "thumb" if thumb_dim else "stats"
    if thumb_dim:
        print(f"  summary: {thumb_dim}-value box thumbnail, "
              f"{int(round((thumb_dim / 3) ** 0.5))}x{int(round((thumb_dim / 3) ** 0.5))}")
    else:
        print("  summary: 54 whole-image statistics")

    has_g3 = hasattr(model, "g3")
    has_gate = hasattr(model, "g1")
    gate_w = {}
    if has_gate:
        gate_w["gate1"] = lin(model.g1)
        gate_w["gate2"] = lin(model.g2)
        if has_g3:
            gate_w["gate3"] = lin(model.g3)

    weights = {
        "trunk": trunk,
        "out": lin(model.out),
        **gate_w,
        "conv1": b64(model.c1.weight.detach().numpy().reshape(12, 3 * 9)),
        "bn1": bn(model.b1),
        "conv2": b64(model.c2.weight.detach().numpy().reshape(12, 12 * 9)),
        "bn2": bn(model.b2),
        "stat": {
            "mu": b64(model.sh_mu.numpy()), "sd": b64(model.sh_sd.numpy()),
            "zmu": b64(model.sh_zmu.numpy()),
            "w0": b64(model.sh_w0.numpy()), "b0": b64(model.sh_b0.numpy()),
            "w1": b64(model.sh_w1.numpy()), "b1": b64(model.sh_b1.numpy()),
            "w2": b64(model.sh_w2.numpy()), "b2": b64(model.sh_b2.numpy()),
        },
        "meta": {
            "tag": tag,
            "model": cfg["model"],
            "n_params": int(sum(p.numel() for p in model.parameters())),
            "ext": int(D.EXT),
            "dim": int(D.DIM),
            "grids": D.GRIDS,
            "steps": D.STEPS,
            "offsets": [[int(y), int(x)] for dy, dx in D.OFFSETS for y, x in zip(dy, dx)],
            "level_start": [int(b) for b in D.BASES],
            "level_count": [int(n * n) for n in D.GRIDS],
            "zero_slot": [int(z) for z in D.ZERO_SLOT],
            "in_trunk": int(model.trunk[0].in_features),
            # what the WASM kernels emit per pixel: descriptor + chroma + local + the nine statistics.
            # The trunk may read more (the per-image summary), which the page folds into the first
            # layer's bias because it is constant per image.
            "base_feat": int(D.DIM + 27 + 48 + 9),
            "sum_dim": sum_dim,
            "sum_kind": sum_kind,
            "thumb_size": int(round((thumb_dim / 3) ** 0.5)) if thumb_dim else 0,
            "hidden": [int(l.weight.shape[0]) for l in model.trunk if isinstance(l, torch.nn.Linear)],
            "out_act": model.out_act,
            "gate_shift": float(getattr(model, "gate_shift", 0.0)),
            "gate_kind": "none" if not has_gate else ("clamp2hc" if has_g3 else "sigmoid"),
            "gate_dim": int(model.g1.in_features) if has_gate else 0,
            "has_hint": bool(model.use_hint),
        },
    }
    wasm_path = ROOT / a.wasm
    wasm_b64 = base64.b64encode(wasm_path.read_bytes()).decode() if wasm_path.exists() else ""
    if not wasm_b64:
        print("warning: no wasm kernel found, the page will run the JS fallback only")

    core = (ROOT / "web" / "core.js").read_text(encoding="utf-8")
    worker = (ROOT / "web" / "worker.js").read_text(encoding="utf-8")
    tpl = (ROOT / a.template).read_text(encoding="utf-8")
    html = (tpl
            .replace("/*__CORE__*/", core)
            .replace("__CORE_SRC__", json.dumps(core))
            .replace("__WORKER_SRC__", json.dumps(worker))
            .replace("__WEIGHTS__", json.dumps(weights))
            .replace("__WASM__", wasm_b64)
            .replace("__TAG__", tag)
            .replace("__PARAMS__", f"{weights['meta']['n_params']:,}")
            .replace("__MODEL__", cfg["model"]))
    out = ROOT / a.out
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(html, encoding="utf-8")
    print(f"wrote {out}  ({len(html) / 1024:.0f} KB)")

    if a.emit_core:
        p = ROOT / a.emit_core
        p.write_text(core, encoding="utf-8")
        print(f"wrote {p}")


if __name__ == "__main__":
    main()
