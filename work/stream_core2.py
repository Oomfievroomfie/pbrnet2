from pathlib import Path

p = Path("web/core.js")
s = p.read_text(encoding="utf-8")

old_head = '''  function infer(rgba, w, h, opts) {
    const o = opts || {};
    if (!L) decode();
    const mode = o.mode || "circular";
    const hint = o.hint === undefined ? 0.5 : o.hint;
    const rate = o.rate || 1;
    if (globalThis.PBR_USE_WASM !== false) init();

    const pyr = buildPyramid(rgba, w, h, mode);
    const g = imageStats(pyr, w, h);
    const s9 = statHead(g);
    const gate = gateValue(g, hint, s9);

    const nw = Math.ceil(w / rate), nh = Math.ceil(h / rate);
    const coarse = new Float32Array(nw * nh * 3);
    const scratch = new Float32Array(META.in_trunk);
    const centres = new Float32Array(27);

    for (let j = 0; j < nh; j++) {'''
assert s.count(old_head) == 1

new_head = '''  // prepare() does the per-image work and returns the lattice size; step() processes rows and
  // reports progress so the page can yield between chunks; result() blends the lattice up.
  let S = null;

  function prepare(rgba, w, h, opts) {
    const o = opts || {};
    if (!L) decode();
    const mode = o.mode || "circular";
    const hint = o.hint === undefined ? 0.5 : o.hint;
    const rate = o.rate || 1;
    if (globalThis.PBR_USE_WASM !== false) init();
    const pyr = buildPyramid(rgba, w, h, mode);
    const g = imageStats(pyr, w, h);
    const s9 = statHead(g);
    const gate = gateValue(g, hint, s9);
    const nw = Math.ceil(w / rate), nh = Math.ceil(h / rate);
    S = { pyr, w, h, mode, hint, rate, nw, nh, gate, s9,
          coarse: new Float32Array(nw * nh * 3), row: 0,
          scratch: new Float32Array(META.in_trunk), centres: new Float32Array(27) };
    return { cols: nw, rows: nh, gate, stats: Array.from(s9) };
  }

  function step(maxRows) {
    if (!S) throw new Error("prepare() first");
    const { pyr, w, h, mode, hint, rate, nw, scratch, centres } = S;
    const end = Math.min(S.nh, S.row + (maxRows || 1));
    for (let j = S.row; j < end; j++) {'''
s = s.replace(old_head, new_head)

# the body loop used `nh` for its bound and then the blending followed; convert both
old_body = '''      const px3 = runTrunk(batch, nw);
      for (let i = 0; i < nw; i++) {
        const src = i * 3, dst = (j * nw + i) * 3;   // px3 is per row, coarse is global
        coarse[dst] = activate(px3[src]);
        coarse[dst + 1] = activate(px3[src + 1]);
        coarse[dst + 2] = activate(px3[src + 2]) * gate;
      }
      if (o.onProgress) o.onProgress((j + 1) / nh);
    }'''
assert s.count(old_body) == 1
new_body = '''      const px3 = runTrunk(batch, nw);
      for (let i = 0; i < nw; i++) {
        const src = i * 3, dst = (j * nw + i) * 3;   // px3 is per row, coarse is global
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

  // whole image in one call, for the test harness and for small images
  function infer(rgba, w, h, opts) {
    prepare(rgba, w, h, opts);
    while (!step(64).done) { /* run to completion */ }
    return result();
  }'''
s = s.replace(old_body, new_body)

# remove the old trailing blend block and the old return
i = s.find("    const out = [new Float32Array(w * h), new Float32Array(w * h), new Float32Array(w * h)];", s.find("function infer("))
j = s.find("  globalThis.PBR = {", i)
assert i > 0 and j > i
# keep the debug helper that sits before the export
k = s.find("  globalThis.PBR = { init, infer, META,", i)
if k > 0:
    s = s[:i] + s[k:]
else:
    s = s[:i] + s[j:]

s = s.replace("globalThis.PBR = { init, infer, META,",
              "globalThis.PBR = { init, prepare, step, result, infer, META,")
p.write_text(s, encoding="utf-8")
print("streaming API installed")
