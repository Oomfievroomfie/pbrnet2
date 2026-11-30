from pathlib import Path

p = Path("web/core.js")
s = p.read_text(encoding="utf-8")

# Replace the monolithic infer() with prepare/step/result plus infer() as a wrapper.
start = s.index("  // full inference; returns three Float32Arrays of w*h")
end = s.index("  globalThis.PBR = {")
old = s[start:end]

new = r'''  // ---------------------------------------------------------------- streaming inference
  // prepare() does the per-image work (pyramid, statistics, gate) and returns the lattice size;
  // step(maxRows) processes lattice rows and returns progress so the page can yield between chunks;
  // result() blends the lattice to full resolution.
  function prepare(rgba, w, h, opts) {
    const o = opts || {};
    if (!L) decode();
    const mode = o.mode || "circular";
    const hint = o.hint === undefined ? 0.5 : o.hint;
    const rate = o.rate || 1;
    const pyr = buildPyramid(rgba, w, h, mode);
    const g = imageStats(pyr, w, h);
    const s9 = statHead(g);
    const gate = gateValue(g, hint, s9);
    const nw = Math.ceil(w / rate), nh = Math.ceil(h / rate);
    S = { pyr, w, h, mode, hint, rate, nw, nh, g, s9, gate,
          coarse: new Float32Array(nw * nh * 3), row: 0,
          scratch: new Float32Array(META.in_trunk), centres: new Float32Array(27) };
    return { cols: nw, rows: nh, gate, stats: Array.from(s9) };
  }

  function step(maxRows) {
    if (!S) throw new Error("prepare() first");
    const { pyr, w, h, mode, hint, rate, nw } = S;
    const end = Math.min(S.nh, S.row + (maxRows || 1));
    const scratch = S.scratch;
    for (let j = S.row; j < end; j++) {
      const batch = new Float32Array(nw * META.in_trunk);
      for (let i = 0; i < nw; i++) {
        const px = scratch;
        px.centres = S.centres;
        buildFeatures(pyr, Math.min(w - 1, i * rate), Math.min(h - 1, j * rate), w, h, mode, hint, px);
        localOp(px, px, DIM + 27);
        px.set(S.s9, DIM + 27 + 48);
        batch.set(px, i * META.in_trunk);
      }
      const px3 = runTrunk(batch, nw);
      for (let i = 0; i < nw; i++) {
        const src = i * 3, dst = (j * nw + i) * 3;
        S.coarse[dst] = activate(px3[src]);
        S.coarse[dst + 1] = activate(px3[src + 1]);
        S.coarse[dst + 2] = activate(px3[src + 2]) * S.gate;
      }
    }
    S.row = end;
    return { done: end >= S.nh, progress: end / S.nh, row: end, rows: S.nh };
  }

  function result() {
    if (!S) throw new Error("prepare() first");
    const { w, h, nw, nh, rate, coarse } = S;
    const out = [new Float32Array(w * h), new Float32Array(w * h), new Float32Array(w * h)];
    for (let y = 0; y < h; y++) {
      const jy = Math.min(Math.floor(y / rate), nh - 1), jy1 = Math.min(jy + 1, nh - 1);
      const wy = rate === 1 ? 0 : (y - jy * rate) / rate;
      for (let x = 0; x < w; x++) {
        const jx = Math.min(Math.floor(x / rate), nw - 1), jx1 = Math.min(jx + 1, nw - 1);
        const wx = rate === 1 ? 0 : (x - jx * rate) / rate;
        for (let ch = 0; ch < 3; ch++) {
          const a = coarse[(jy * nw + jx) * 3 + ch];
          const b = coarse[(jy * nw + jx1) * 3 + ch];
          const c = coarse[(jy1 * nw + jx) * 3 + ch];
          const d = coarse[(jy1 * nw + jx1) * 3 + ch];
          const left = a + (b - a) * wx, right = c + (d - c) * wx;
          out[ch][y * w + x] = left + (right - left) * wy;
        }
      }
    }
    return { roughness: out[0], ao: out[1], metalness: out[2],
             w, h, hint: S.hint, mode: S.mode, rate, gate: S.gate, stats: Array.from(S.s9) };
  }

  // convenience: whole image in one call, for the test harness and small images
  function infer(rgba, w, h, opts) {
    prepare(rgba, w, h, opts);
    while (!step(64).done) { /* run to completion */ }
    return result();
  }

'''
s = s[:start] + new + s[end:]
s = s.replace("  globalThis.PBR = { init, infer, META };",
              "  globalThis.PBR = { init, prepare, step, result, infer, META };")
# S is needed by the streaming functions
s = s.replace("  let L = null;   // decoded weights",
              "  let S = null;   // current streaming state\n  let L = null;   // decoded weights")
p.write_text(s, encoding="utf-8")
print("core.js: prepare/step/result added, infer kept as a wrapper")
