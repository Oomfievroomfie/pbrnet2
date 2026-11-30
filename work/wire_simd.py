from pathlib import Path

p = Path("web/core.js")
s = p.read_text(encoding="utf-8")

# transpose on upload and call the SIMD kernel
old = """    const tw = L.trunk.map(l => {
      const pw = af(l.w.length); putF(l.w, pw);
      const pb = af(l.b.length); putF(l.b, pb);
      return [pw, pb];
    });
    const pow = af(L.out.w.length); putF(L.out.w, pow);
    const pob = af(L.out.b.length); putF(L.out.b, pob);"""
assert s.count(old) == 1
new = """    // weights go up transposed: wt[i * rows + o], which lets the SIMD kernel accumulate four
    // outputs per broadcast of one input
    const transpose = (w, rows, cols) => {
      const t = new Float32Array(cols * rows);
      for (let o = 0; o < rows; o++) {
        for (let i = 0; i < cols; i++) t[i * rows + o] = w[o * cols + i];
      }
      return t;
    };
    const tw = L.trunk.map((l, idx) => {
      const rows = l.b.length, cols = l.w.length / rows;
      const wt = transpose(l.w, rows, cols);
      const pw = af(wt.length); putF(wt, pw);
      const pb = af(l.b.length); putF(l.b, pb);
      return [pw, pb];
    });
    const outRows = L.out.b.length, outCols = L.out.w.length / outRows;
    const outT = transpose(L.out.w, outRows, outCols);
    const pow = af(outT.length); putF(outT, pow);
    const pob = af(L.out.b.length); putF(L.out.b, pob);"""
s = s.replace(old, new)

s = s.replace("M.matmul_batch(cur, S.nw, curDim, P.tw[layer][0], P.tw[layer][1], a, rows);",
              "M.matmul_simd(cur, S.nw, curDim, P.tw[layer][0], P.tw[layer][1], a, rows);")
s = s.replace("M.matmul_batch(cur, S.nw, curDim, P.pow, P.pob, P.out3, 3);",
              "M.matmul_simd(cur, S.nw, curDim, P.pow, P.pob, P.out3, 3);")
s = s.replace("M.matmul_batch(cur, 1, curDim, P.tw[layer][0], P.tw[layer][1], a, rows);",
              "M.matmul_simd(cur, 1, curDim, P.tw[layer][0], P.tw[layer][1], a, rows);")
s = s.replace("M.matmul_batch(cur, 1, curDim, P.pow, P.pob, P.out3, 3);",
              "M.matmul_simd(cur, 1, curDim, P.pow, P.pob, P.out3, 3);")
p.write_text(s, encoding="utf-8")
print("core uses the SIMD matmul with transposed weights")
