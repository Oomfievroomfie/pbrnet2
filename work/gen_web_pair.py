"""One inference page holding two models with a checkbox that switches between them.

Both runs are the annealed lr-2e-3 pair, so the page compares "gate" against "no gate" on the same image
with one click. The page is built from the same template, core and kernels as `work/gen_web.py`; the only
additions are a second weight set, a checkbox before `</main>`, and a handler that points
`globalThis.PBR_WEIGHTS` at the chosen set, re-inits the core, and re-runs inference on the loaded image.

Usage: python work/gen_web_pair.py
"""
import base64
import json
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "work"))
from pbrnet import descriptor as D  # noqa: E402
from pbrnet import models as M  # noqa: E402

PAIR = [
    ("gate", "runs/gate_new2", "last.pt", "strict model"),
    ("nogate", "runs/nogate_new2", "last.pt", "permissive model"),
]
OUT = ROOT / "web" / "pbr_infer_pair_lr2cos.html"


def b64(a):
    return base64.b64encode(np.ascontiguousarray(a, dtype=np.float32).tobytes()).decode()


def lin(layer):
    return {"w": b64(layer.weight.detach().numpy()), "b": b64(layer.bias.detach().numpy())}


def bn(layer):
    return {"w": b64(layer.weight.detach().numpy()), "b": b64(layer.bias.detach().numpy()),
            "m": b64(layer.running_mean.detach().numpy()),
            "v": b64(layer.running_var.detach().numpy()), "eps": float(layer.eps)}


def weights_for(run, which):
    cfg = json.loads((ROOT / run / "config.json").read_text())
    state = torch.load(ROOT / run / which, map_location="cpu", weights_only=True)
    model = M.build(cfg["model"])
    model.load_state_dict(state)
    model.eval()
    trunk = [lin(m) for m in model.trunk if isinstance(m, torch.nn.Linear)]
    thumb_dim = int(getattr(model, "thumb_dim", 0))
    w = {
        "trunk": trunk,
        "out": lin(model.out),
        "conv1": b64(model.c1.weight.detach().numpy().reshape(12, 3 * 9)),
        "bn1": bn(model.b1),
        "conv2": b64(model.c2.weight.detach().numpy().reshape(12, 12 * 9)),
        "bn2": bn(model.b2),
        "stat": {k: b64(getattr(model, f"sh_{k}").numpy()) for k in
                 ("mu", "sd", "zmu", "w0", "b0", "w1", "b1", "w2", "b2")},
        "meta": {
            "tag": run.split("/")[-1], "model": cfg["model"],
            "n_params": int(sum(p.numel() for p in model.parameters())),
            "ext": int(D.EXT), "dim": int(D.DIM), "grids": D.GRIDS, "steps": D.STEPS,
            "offsets": [[int(y), int(x)] for dy, dx in D.OFFSETS for y, x in zip(dy, dx)],
            "level_start": [int(b) for b in D.BASES],
            "level_count": [int(n * n) for n in D.GRIDS],
            "zero_slot": [int(z) for z in D.ZERO_SLOT],
            "in_trunk": int(model.trunk[0].in_features),
            "base_feat": int(D.DIM + 27 + 48 + 9),
            "sum_dim": thumb_dim if thumb_dim else 54,
            "sum_kind": "thumb" if thumb_dim else "stats",
            "thumb_size": int(round((thumb_dim / 3) ** 0.5)) if thumb_dim else 0,
            "hidden": [int(l.weight.shape[0]) for l in model.trunk if isinstance(l, torch.nn.Linear)],
            "out_act": model.out_act,
            "gate_shift": float(getattr(model, "gate_shift", 0.0)),
            "gate_kind": "none" if not hasattr(model, "g1") else (
                "clamp2hc" if hasattr(model, "g3") else "sigmoid"),
            "gate_dim": int(model.g1.in_features) if hasattr(model, "g1") else 0,
            "has_hint": bool(model.use_hint),
        },
    }
    if hasattr(model, "g1"):
        w["gate1"] = lin(model.g1)
        w["gate2"] = lin(model.g2)
        if hasattr(model, "g3"):
            w["gate3"] = lin(model.g3)
    return w


def main():
    sets, labels = {}, []
    for key, run, which, label in PAIR:
        sets[key] = weights_for(run, which)
        labels.append((key, label, sets[key]["meta"]["model"], sets[key]["meta"]["n_params"]))
        print(f"  {key:7s} {run:22s} {which}  {sets[key]['meta']['n_params']} params")

    wasm = ROOT / "web" / "pbr_kernels.wasm"
    core = (ROOT / "web" / "core.js").read_text(encoding="utf-8")
    worker = (ROOT / "web" / "worker.js").read_text(encoding="utf-8")
    tpl = (ROOT / "web" / "template.html").read_text(encoding="utf-8")

    first = PAIR[0][0]
    checkbox = ('<p><label title="Strict calls a surface metal only where it is sure, so plastic and '
                'wood stay non-metal; unchecked, metal is added more readily.">'
                '<input type="checkbox" id="strict" checked> use strict model</label></p>\n</main>')
    switch = f"""
// ---- two models, one page: swap the weight set and re-run ----
const MODEL_SETS = {{ {", ".join(f"{k}: W_{k}" for k, *_ in PAIR)} }};
const MODEL_LABELS = {{ {", ".join(f'{k}: "{lbl}"' for k, lbl in ((p[0], p[3]) for p in PAIR))} }};
globalThis.PBR_WEIGHTS = MODEL_SETS["{first}"];
document.addEventListener("change", (e) => {{
  if (e.target && e.target.id === "strict") {{
    const key = e.target.checked ? "{first}" : "nogate";
    // setWeights clears the core's latched weights and the worker pool, then re-inits; PBR.init() alone
    // is a no-op after the first call and the workers keep the weights they started with
    globalThis.PBR_WEIGHTS = MODEL_SETS[key];
    const info = PBR.setWeights(MODEL_SETS[key]);
    $("engine").innerHTML = info.wasm ? "<b>WASM</b> kernels" : "no kernels";
    const nm = $("modelname");
    if (nm) nm.textContent = MODEL_LABELS[key];
    // no automatic run: switching only chooses which model the next Run uses
  }}
}});
"""
    html = (tpl
            .replace("const WEIGHTS = __WEIGHTS__;", "const WEIGHTS = null;")
            .replace("const WASM_B64 = \"__WASM__\";",
                     "const WASM_B64 = \"" + base64.b64encode(wasm.read_bytes()).decode() + "\";")
            .replace("__CORE_SRC__", json.dumps(core))
            .replace("__WORKER_SRC__", json.dumps(worker))
            .replace("/*__CORE__*/", core)
            .replace("__TAG__", "pair_lr2cos")
            .replace("__PARAMS__", " + ".join(f"{n:,}" for _, _, _, n in labels))
            .replace("__MODEL__", '<span id="modelname">' + labels[0][1] + "</span>")
            .replace("</main>", checkbox)
            .replace("/*__CORE__*/", core))
    # the weight sets themselves, then the switcher, before the page's own init call
    decls = "\n".join(f"const W_{k} = {json.dumps(v)};" for k, v in sets.items())
    html = html.replace("globalThis.PBR_WEIGHTS = WEIGHTS;", decls + "\n" + switch)
    # the switcher must run before setEngine(), which is defined after this script block starts
    OUT.write_text(html, encoding="utf-8")
    print(f"wrote {OUT} ({OUT.stat().st_size / 1024:.0f} KB)")
    write_pages_site(html)


def write_pages_site(html):
    """Mirror the page into docs/, which is what GitHub Pages serves.

    The repo itself is 0.9 GB, over Pages' 1 GB site limit, so serving from the root would fail (and would
    publish the training data). docs/ holds only the pages, `.nojekyll` so nothing is processed as a Jekyll
    site, and an index that links them. Point Pages at main /docs.
    """
    docs = ROOT / "docs"
    docs.mkdir(exist_ok=True)
    (docs / OUT.name).write_text(html, encoding="utf-8")
    (docs / ".nojekyll").write_text("", encoding="utf-8")
    pages = sorted(p.name for p in docs.glob("*.html") if p.name != "index.html")
    links = "\n".join(f'      <li><a href="{p}">{p}</a></li>' for p in pages)
    (docs / "index.html").write_text(
        "<!doctype html>\n<html lang=\"en\"><head><meta charset=\"utf-8\">"
        "<title>PBRNet inference pages</title>\n"
        "<style>body{font:15px/1.5 system-ui,sans-serif;margin:40px auto;max-width:44em;padding:0 16px}"
        "code{background:#f4f4f4;padding:1px 4px;border-radius:3px}</style></head><body>\n"
        "<h1>PBRNet inference pages</h1>\n"
        "<p>Each page is self-contained: weights, kernels and the inference core are embedded, "
        "so it runs offline once loaded.</p>\n<ul>\n" + links + "\n</ul>\n"
        "<p><code>" + OUT.name + "</code> holds both models of the lr-2e-3 annealed pair, with a "
        "checkbox that switches between the strict (gated) and permissive ones.</p>\n"
        "</body></html>\n", encoding="utf-8")
    print(f"wrote {docs / OUT.name} and {docs / 'index.html'} (Pages site: {len(pages)} page(s))")


if __name__ == "__main__":
    main()
