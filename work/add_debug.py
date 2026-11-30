from pathlib import Path

p = Path("web/core.js")
s = p.read_text(encoding="utf-8")
old = "  globalThis.PBR = { init, prepare, step, result, infer, META };"
assert s.count(old) == 1
new = """  // intermediate values for one lattice point, for the test harness
  function debug(rgba, w, h, opts, px, py) {
    const o = Object.assign({}, opts || {});
    prepare(rgba, w, h, o);
    const rate = S.rate;
    M.row_features(py, 1, rate, S.hint, P.dims[0], P.feat);
    const feat = f32view(P.feat, P.dims[0]).slice();
    let cur = P.feat, curDim = P.dims[0], a = P.bufs[0], b = P.bufs[1];
    for (let layer = 0; layer < P.dims.length - 1; layer++) {
      const rows = P.dims[layer + 1];
      M.matmul_batch(cur, 1, curDim, P.tw[layer][0], P.tw[layer][1], a, rows);
      M.leaky_inplace(a, rows);
      cur = a; curDim = rows;
      const t = a; a = b; b = t;
    }
    M.matmul_batch(cur, 1, curDim, P.pow, P.pob, P.out3, 3);
    return {
      g: Array.from(S.g), s9: Array.from(S.s9), gate: S.gate,
      desc: Array.from(feat.subarray(0, META.dim)),
      chroma: Array.from(feat.subarray(META.dim, META.dim + 27)),
      local: Array.from(feat.subarray(META.dim + 27, META.dim + 27 + 48)),
      logits: Array.from(f32view(P.out3, 3).slice()),
    };
  }

  globalThis.PBR = { init, prepare, step, result, infer, debug, META };"""
s = s.replace(old, new)
p.write_text(s, encoding="utf-8")
print("debug() added")
