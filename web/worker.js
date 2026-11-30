// Body of a pool worker. The page builds the worker source as core.js followed by this file, so a
// worker is exactly the same inference code as the page, restricted to the lattice rows it is given.
//
// Protocol (main -> worker): init {weights, wasm}; prepare {rgba, w, h, mode, hint, rate, strip};
// run {count}. Worker -> main: ready {wasm}; prepared {cols, rows, gate, stats}; rows {data} with the
// rows of its band, in order, transferred.

let cols = 0;

self.onmessage = (e) => {
  const d = e.data;
  if (d.type === "init") {
    globalThis.PBR_WEIGHTS = d.weights;
    if (d.wasm) globalThis.PBR_WASM = new Uint8Array(d.wasm);
    const info = PBR.init();
    self.postMessage({ type: "ready", wasm: info.wasm });
    return;
  }
  if (d.type === "prepare") {
    const info = PBR.prepare(d.rgba, d.w, d.h,
      { mode: d.mode, hint: d.hint, rate: d.rate, strip: d.strip });
    cols = info.cols;
    self.postMessage({ type: "prepared", cols: info.cols, rows: info.rows,
                       gate: info.gate, stats: info.stats });
    return;
  }
  if (d.type === "run") {
    const before = PBR.lattice().row;
    PBR.step(d.count);
    const L = PBR.lattice();
    const count = L.row - before;
    const data = L.data.slice(before * cols * 3, (before + count) * cols * 3);
    self.postMessage({ type: "rows", count, data }, [data.buffer]);
    return;
  }
};
