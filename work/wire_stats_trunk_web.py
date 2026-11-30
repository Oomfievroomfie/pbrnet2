"""Teach the page the 'statistics in the trunk' layer layout, by folding the extra columns into the bias.

`descrconvgate_stat9hint2st` feeds 810 numbers to the trunk: the 756 the WASM kernels produce
(descriptor + chroma + local operator + the nine statistics) plus the 54 whole-image statistics. Those
54 are constant for the whole image, so

    out[o] = b1[o] + sum_{i<756} W[o][i] x[i] + sum_{i>=756} W[o][i] stats[i-756]

needs no per-pixel work at all: the last term is a 192-number vector computed once per image and added to
the first layer's bias. That keeps the kernel and the SIMD path unchanged.
"""
from pathlib import Path

p = Path("web/core.js")
s = p.read_text(encoding="utf-8")

old = """  // Set on the first init(): a worker gets its weights by message, after this file has loaded.
  let W = null, META = null;"""
assert s.count(old) == 1, s.count(old)
new = """  // Set on the first init(): a worker gets its weights by message, after this file has loaded.
  let W = null, META = null;

  // What the WASM kernels emit per pixel, and what the trunk expects. They differ when the trunk also
  // reads the 54 whole-image statistics (section 8.20), which are folded into the first bias instead.
  function nfeat() { return META.base_feat || META.in_trunk; }"""
s = s.replace(old, new)

old = """    const tw = L.trunk.map((l, idx) => {
      const rows = l.b.length, cols = l.w.length / rows;
      const wt = transpose(l.w, rows, cols);
      const pw = af(wt.length); putF(wt, pw);
      const pb = af(l.b.length); putF(l.b, pb);
      return [pw, pb];
    });"""
assert s.count(old) == 1
new = """    const tw = L.trunk.map((l, idx) => {
      const rows = l.b.length, cols = l.w.length / rows;
      const wt = transpose(l.w, rows, cols);
      const pw = af(wt.length); putF(wt, pw);
      const pb = af(l.b.length); putF(l.b, pb);
      return [pw, pb];
    });
    // the trunk columns the kernels do not produce: W1's tail, for the bias fold in prepare()
    let tailW = null;
    if (META.in_trunk > nfeat()) {
      const rows = L.trunk[0].b.length, cols = L.trunk[0].w.length / rows;
      const ntail = cols - nfeat();
      if (ntail !== 54) throw new Error("expected 54 statistics columns, got " + ntail);
      tailW = new Float32Array(rows * ntail);
      for (let o = 0; o < rows; o++) {
        for (let j = 0; j < ntail; j++) tailW[o * ntail + j] = L.trunk[0].w[o * cols + nfeat() + j];
      }
    }"""
s = s.replace(old, new)

old = """    const dims = [META.in_trunk, ...META.hidden];
    const maxH = Math.max(...dims);
    P = { tw, pow, pob, dims,"""
assert s.count(old) == 1
new = """    const dims = [nfeat(), ...META.hidden];
    const maxH = Math.max(...dims);
    P = { tw, pow, pob, dims, tailW, b1: L.trunk[0].b,"""
s = s.replace(old, new)

old = """    M.set_tables(pOff, pStart, pCount, pZero, w, h, META.ext);
  }"""
assert s.count(old) == 1
new = """    M.set_tables(pOff, pStart, pCount, pZero, w, h, META.ext);
  }

  // stats x W1's tail, added to the first layer's bias: exact for this layout and free per pixel
  function foldStatsIntoBias() {
    if (!P.tailW) return;
    const rows = P.b1.length, ntail = 54;
    const g = new Float32Array(MEM.buffer, P.g54, 54);
    const b = new Float32Array(rows);
    b.set(P.b1);
    for (let o = 0; o < rows; o++) {
      let v = 0;
      const q = o * ntail;
      for (let j = 0; j < ntail; j++) v += P.tailW[q + j] * g[j];
      b[o] += v;
    }
    putF(b, P.tw[0][1]);
  }"""
s = s.replace(old, new)

old = """    M.image_stats(P.g54);
    const g = new Float32Array(54);
    g.set(new Float32Array(MEM.buffer, P.g54, 54));"""
assert s.count(old) == 1
new = """    M.image_stats(P.g54);
    const g = new Float32Array(54);
    g.set(new Float32Array(MEM.buffer, P.g54, 54));
    foldStatsIntoBias();"""
s = s.replace(old, new)

p.write_text(s, encoding="utf-8")
print("core.js: statistics columns are folded into the first trunk layer's bias")
