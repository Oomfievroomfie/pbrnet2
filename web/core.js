// core.js - inference for the generated page.
//
// The per-pixel work runs in WebAssembly (pbr_kernels.wasm): extended image, compact pyramid, the
// 672-number descriptor, chroma, the local operator, whole-image statistics and the dense matmuls.
// JavaScript keeps the cheap per-image work (nine-statistic head, gate), the output head, the lattice
// blending and the streaming loop.

(function () {
  "use strict";

  // Set on the first init(): a worker gets its weights by message, after this file has loaded.
  let W = null, META = null;

  // What the WASM kernels emit per pixel, and what the trunk expects. They differ when the trunk also
  // reads a per-image summary (section 8.20 onward), which is constant per image and is folded into the
  // first layer's bias instead of being recomputed per pixel.
  function nfeat() { return META.base_feat || META.in_trunk; }

  // The per-set summary took two forms in this study:
  //   sum_kind "stats" - the 54-number whole-image statistics (9 octave levels x per-channel mean and
  //                      RMS), computed by the wasm kernel M.image_stats. Moments, so no per-pixel
  //                      augmentation function could ever be applied to them (REPORT 8.27, 8.28).
  //   sum_kind "thumb" - an 8x8x3 = 192-value box thumbnail of the image: values, so the training
  //                      augmentation applies to it directly. Computed in JS here, because it is a few
  //                      thousand multiply-adds per image, not per pixel.
  function nsum() { return META.sum_dim || 54; }
  function sumIsThumb() { return META.sum_kind === "thumb"; }

  // Box thumbnail, block edges exactly as work/build_thumbs.py:box_thumb computes them:
  //   edges = floor(linspace(0, n, size+1)), with an empty block widened to one column/row.
  // rgba is the 8-bit image, so the values are in [0, 1] like the tensors the model was trained on.
  function boxThumb(rgba, w, h, size) {
    const out = new Float32Array(size * size * 3);
    const ey = new Int32Array(size + 1), ex = new Int32Array(size + 1);
    for (let i = 0; i <= size; i++) {
      ey[i] = Math.floor((i * h) / size);
      ex[i] = Math.floor((i * w) / size);
    }
    for (let i = 0; i < size; i++) {
      const y0 = ey[i], y1 = Math.max(ey[i + 1], y0 + 1);
      for (let j = 0; j < size; j++) {
        const x0 = ex[j], x1 = Math.max(ex[j + 1], x0 + 1);
        let r = 0, g = 0, b = 0, n = 0;
        for (let y = y0; y < y1; y++) {
          let p = (y * w + x0) * 4;
          for (let x = x0; x < x1; x++, p += 4) {
            r += rgba[p]; g += rgba[p + 1]; b += rgba[p + 2]; n++;
          }
        }
        const q = (i * size + j) * 3;
        out[q] = r / (n * 255); out[q + 1] = g / (n * 255); out[q + 2] = b / (n * 255);
      }
    }
    return out;
  }

  function b64f32(b64) {
    const bin = atob(b64);
    const bytes = new Uint8Array(bin.length);
    for (let i = 0; i < bin.length; i++) bytes[i] = bin.charCodeAt(i);
    return new Float32Array(bytes.buffer);
  }
  function sigmoid(x) { return 1 / (1 + Math.exp(-x)); }

  let L = null, M = null, MEM = null, P = null, S = null, KERNELS = false;

  function decode() {
    L = {
      trunk: W.trunk.map(o => ({ w: b64f32(o.w), b: b64f32(o.b) })),
      out: { w: b64f32(W.out.w), b: b64f32(W.out.b) },
      // an arm with no gate subnetwork carries no gate weights: metalness is the trunk's own channel
      gate1: W.gate1 ? { w: b64f32(W.gate1.w), b: b64f32(W.gate1.b) } : null,
      gate2: W.gate2 ? { w: b64f32(W.gate2.w), b: b64f32(W.gate2.b) } : null,
      // GateTwoHiddenClamp checkpoints carry a third gate layer; the base arm's gate stops at gate2
      gate3: W.gate3 ? { w: b64f32(W.gate3.w), b: b64f32(W.gate3.b) } : null,
      conv1: b64f32(W.conv1), conv2: b64f32(W.conv2),
      bn1: { w: b64f32(W.bn1.w), b: b64f32(W.bn1.b), m: b64f32(W.bn1.m), v: b64f32(W.bn1.v), eps: W.bn1.eps },
      bn2: { w: b64f32(W.bn2.w), b: b64f32(W.bn2.b), m: b64f32(W.bn2.m), v: b64f32(W.bn2.v), eps: W.bn2.eps },
      stat: {
        mu: b64f32(W.stat.mu), sd: b64f32(W.stat.sd), zmu: b64f32(W.stat.zmu),
        w0: b64f32(W.stat.w0), b0: b64f32(W.stat.b0),
        w1: b64f32(W.stat.w1), b1: b64f32(W.stat.b1),
        w2: b64f32(W.stat.w2), b2: b64f32(W.stat.b2),
      },
    };
  }

  function instantiate() {
    if (!globalThis.PBR_WASM || !globalThis.PBR_WASM.length) return;
    try {
      const inst = new WebAssembly.Instance(new WebAssembly.Module(globalThis.PBR_WASM), {});
      M = inst.exports;
      MEM = M.memory;
      KERNELS = typeof M.row_features === "function";
    } catch (e) {
      M = null;
      KERNELS = false;
    }
  }

  function af(n) { return M.alloc(n * 4); }
  function putF(a, p) { new Float32Array(MEM.buffer, p, a.length).set(a); }
  function putI(a, p) { new Int32Array(MEM.buffer, p, a.length).set(a); }

  function uploadKernels(w, h, nw) {
    const offs = new Int32Array(META.offsets.length * 2);
    META.offsets.forEach((o, i) => { offs[2 * i] = o[0]; offs[2 * i + 1] = o[1]; });
    const pOff = af(offs.length); putI(offs, pOff);
    const pStart = af(9); putI(new Int32Array(META.level_start), pStart);
    const pCount = af(9); putI(new Int32Array(META.level_count), pCount);
    const pZero = af(9); putI(new Int32Array(META.zero_slot), pZero);

    const pC1 = af(L.conv1.length); putF(L.conv1, pC1);
    const pC2 = af(L.conv2.length); putF(L.conv2, pC2);
    const q1 = {}, q2 = {};
    for (const k of ["w", "b", "m", "v"]) {
      q1[k] = af(L.bn1[k].length); putF(L.bn1[k], q1[k]);
      q2[k] = af(L.bn2[k].length); putF(L.bn2[k], q2[k]);
    }
    M.set_conv(1, pC1, 3, 12, q1.w, q1.b, q1.m, q1.v, L.bn1.eps);
    M.set_conv(2, pC2, 12, 12, q2.w, q2.b, q2.m, q2.v, L.bn2.eps);

    // weights go up transposed: wt[i * rows + o], which lets the SIMD kernel accumulate four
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
    // the trunk columns the kernels do not produce: W1's tail, for the bias fold in prepare()
    let tailW = null;
    if (META.in_trunk > nfeat()) {
      const rows = L.trunk[0].b.length, cols = L.trunk[0].w.length / rows;
      const ntail = cols - nfeat();
      if (ntail !== nsum()) {
        throw new Error("expected " + nsum() + " summary columns, got " + ntail);
      }
      tailW = new Float32Array(rows * ntail);
      for (let o = 0; o < rows; o++) {
        for (let j = 0; j < ntail; j++) tailW[o * ntail + j] = L.trunk[0].w[o * cols + nfeat() + j];
      }
    }
    const outRows = L.out.b.length, outCols = L.out.w.length / outRows;
    const outT = transpose(L.out.w, outRows, outCols);
    const pow = af(outT.length); putF(outT, pow);
    const pob = af(L.out.b.length); putF(L.out.b, pob);

    const dims = [nfeat(), ...META.hidden];
    const maxH = Math.max(...dims);
    P = { tw, pow, pob, dims, tailW, b1: L.trunk[0].b,
          feat: af(nw * dims[0]), a: af(nw * maxH), b: af(nw * maxH),
          out3: af(nw * 3), sum: af(nsum()), s9: af(9) };
    M.set_tables(pOff, pStart, pCount, pZero, w, h, META.ext);
  }

  // summary x W1's tail, added to the first layer's bias: exact for this layout and free per pixel
  function foldSumIntoBias(sum) {
    if (!P.tailW) return;
    const rows = P.b1.length, ntail = nsum();
    const b = new Float32Array(rows);
    b.set(P.b1);
    for (let o = 0; o < rows; o++) {
      let v = 0;
      const q = o * ntail;
      for (let j = 0; j < ntail; j++) v += P.tailW[q + j] * sum[j];
      b[o] += v;
    }
    putF(b, P.tw[0][1]);
  }

  // The nine-number head: summary -> nine per-material output statistics. Widths are read from the
  // weights, so the same code serves the 54-number statistics and the 192-value thumbnail.
  function statHead(g) {
    const Sc = L.stat;
    const n = Sc.mu.length, h1 = Sc.b0.length, h2 = Sc.b1.length;
    const t = new Float32Array(h1), u = new Float32Array(h2), s9 = new Float32Array(9);
    for (let i = 0; i < h1; i++) {
      let v = Sc.b0[i];
      const q = i * n;
      for (let j = 0; j < n; j++) v += Sc.w0[q + j] * ((g[j] - Sc.mu[j]) / Sc.sd[j]);
      t[i] = Math.tanh(v);
    }
    for (let i = 0; i < h2; i++) {
      let v = Sc.b1[i];
      const q = i * h1;
      for (let j = 0; j < h1; j++) v += Sc.w1[q + j] * t[j];
      u[i] = Math.tanh(v);
    }
    for (let i = 0; i < 9; i++) {
      let v = Sc.b2[i] + Sc.zmu[i];
      const q = i * h2;
      for (let j = 0; j < h2; j++) v += Sc.w2[q + j] * u[j];
      // clamped to representable ranges, matching models.py: a mean in [0, 1], a std/MAD in (0, 0.5]
      if (i < 3) {
        s9[i] = sigmoid(v);
      } else {
        const e = Math.exp(v);
        s9[i] = e < 1e-4 ? 1e-4 : (e > 0.5 ? 0.5 : e);
      }
    }
    return s9;
  }

  function gateValue(g, hint, s9) {
    // no gate subnetwork at all: the mask is identically 1 and metalness passes through untouched
    if (META.gate_kind === "none") return 1;
    const n = nsum();
    const width = L.gate1.w.length / L.gate1.b.length;          // sum + hint + nine, from the weights
    const inp = new Float32Array(width);
    inp.set(g, 0); inp[n] = hint; inp.set(s9, n + 1);
    // 202 -> 32 relu
    const h1 = new Float32Array(L.gate1.b.length);
    for (let i = 0; i < h1.length; i++) {
      let v = L.gate1.b[i];
      const q = i * width;
      for (let j = 0; j < width; j++) v += L.gate1.w[q + j] * inp[j];
      h1[i] = Math.max(0, v);
    }
    let learned;
    if (META.gate_kind === "clamp2hc") {
      // GateTwoHiddenClamp: 32 -> 32 relu, 32 -> 1 linear, value clamped to [0, 1]. In training the
      // gradient passes through that clamp unchanged; the page only evaluates the forward value.
      const h2 = new Float32Array(L.gate2.b.length);
      for (let i = 0; i < h2.length; i++) {
        let v = L.gate2.b[i];
        const q = i * h1.length;
        for (let j = 0; j < h1.length; j++) v += L.gate2.w[q + j] * h1[j];
        h2[i] = Math.max(0, v);
      }
      let pre = L.gate3.b[0];
      for (let i = 0; i < h2.length; i++) pre += L.gate3.w[i] * h2[i];
      pre += (META.gate_shift || 0);
      learned = pre < 0 ? 0 : (pre > 1 ? 1 : pre);
    } else {
      // the base arm: 32 -> 1, then sigmoid
      let z = L.gate2.b[0];
      for (let i = 0; i < h1.length; i++) z += L.gate2.w[i] * h1[i];
      // gate_shift is the threshold fitted on dev (section 8.21); 0 reproduces the pre-8.21 behaviour
      learned = sigmoid(z + (META.gate_shift || 0));
    }
    const t = Math.min(1, Math.abs(2 * hint - 1));
    return (1 - t) * learned + t * hint;
  }

  function activate(v) {
    // the head does NOT clamp: 1.2*sigmoid(x) - 0.1 ranges over [-0.1, 1.1] and PyTorch's predict()
    // clamps the *product* with the gate afterwards. Clamping here instead loses up to (1 - gate) on
    // saturated pixels (visible as 0.02 where the gate is 0.98).
    if (META.out_act === "scaled") return 1.2 * sigmoid(v) - 0.1;
    if (META.out_act === "sigmoid") return sigmoid(v);
    return v;
  }

  function clamp01(v) { return v < 0 ? 0 : (v > 1 ? 1 : v); }

  function init() {
    if (!W) {
      W = globalThis.PBR_WEIGHTS;
      META = W && W.meta;
    }
    if (!L) decode();
    if (!M) instantiate();
    return { wasm: KERNELS, meta: META };
  }

  function prepare(rgba, w, h, opts) {
    const o = opts || {};
    init();
    if (!KERNELS) throw new Error("the WebAssembly kernels failed to load");
    const mode = (o.mode || "circular") === "circular" ? 0 : 1;
    const hint = o.hint === undefined ? 0.5 : o.hint;
    const rate = o.rate || 1;
    const nw = Math.ceil(w / rate), nh = Math.ceil(h / rate);

    M.reset_all();
    const pImg = af(w * h);
    new Uint8Array(MEM.buffer, pImg, w * h * 4).set(rgba);
    M.set_image(pImg, w, h, mode, META.ext);
    M.build_pyramid();
    uploadKernels(w, h, nw);
    // the per-image summary: either the 54 statistics from the wasm kernel, or the 8x8 box thumbnail in
    // JS. Both are constant per image, so both are folded into the first layer's bias below.
    let g;
    if (sumIsThumb()) {
      g = boxThumb(rgba, w, h, META.thumb_size || 8);
    } else {
      M.image_stats(P.sum);
      g = new Float32Array(nsum());
      g.set(new Float32Array(MEM.buffer, P.sum, nsum()));
    }
    foldSumIntoBias(g);
    const s9 = statHead(g);
    const gate = gateValue(g, hint, s9);
    putF(s9, P.s9);

    // A strip restricts this instance to one band of lattice rows; that is how a pool worker is told
    // which rows are its own. With no strip this is the whole image, start to finish.
    const strip = Array.isArray(o.strip) ? [Math.max(0, o.strip[0] | 0), Math.min(nh, o.strip[1] | 0)] : null;
    S = { w, h, mode: o.mode || "circular", modeInt: mode, hint, rate, nw, nh,
          g, s9, gate, coarse: new Float32Array(nw * nh * 3),
          strip, row: strip ? strip[0] : 0, end: strip ? strip[1] : nh };
    return { cols: nw, rows: nh, gate, stats: Array.from(s9), kernels: true };
  }

  function step(maxRows) {
    if (!S) throw new Error("prepare() first");
    const end = Math.min(S.end, S.row + (maxRows || 1));
    const dims = P.dims;
    for (let j = S.row; j < end; j++) {
      M.row_features(j * S.rate, 0, S.nw, S.rate, S.hint, dims[0], P.feat, P.s9);
      let cur = P.feat, curDim = dims[0], a = P.a, b = P.b;
      for (let layer = 0; layer < dims.length - 1; layer++) {
        const rows = dims[layer + 1];
        M.matmul_simd(cur, S.nw, curDim, P.tw[layer][0], P.tw[layer][1], a, rows);
        M.leaky_inplace(a, S.nw * rows);
        cur = a; curDim = rows;
        const t = a; a = b; b = t;
      }
      M.matmul_simd(cur, S.nw, curDim, P.pow, P.pob, P.out3, 3);
      const view = new Float32Array(MEM.buffer, P.out3, S.nw * 3);
      for (let i = 0; i < S.nw; i++) {
        const src = i * 3, dst = (j * S.nw + i) * 3;
        const r = activate(view[src]), m = activate(view[src + 1]), met = activate(view[src + 2]);
        // clamp after the gate, not before: PyTorch's predict() clamps the *product*, so clamping the
        // head output first loses up to (1 - gate) wherever the head saturates, which is visible as
        // 0.02 on a saturated metal pixel when the gate is 0.98 instead of 1.00
        S.coarse[dst] = clamp01(r);
        S.coarse[dst + 1] = clamp01(m);
        S.coarse[dst + 2] = clamp01(met * S.gate);
      }
    }
    S.row = end;
    const base = S.strip ? S.strip[0] : 0, span = S.end - base;
    return { done: end >= S.end, progress: span ? (end - base) / span : 1,
             row: end - base, rows: span };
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
    return { roughness: out[0], ao: out[1], metalness: out[2], w, h,
             hint: S.hint, mode: S.mode, rate, gate: S.gate, stats: Array.from(S.s9) };
  }

  function lattice() {
    if (!S) return null;
    const done = S.threaded ? S.next.every((n, i) => n >= S.bands[i][1]) : S.row >= S.end;
    return { cols: S.nw, rows: S.nh, data: S.coarse, row: S.threaded ? 0 : S.row, done };
  }

  function infer(rgba, w, h, opts) {
    prepare(rgba, w, h, opts);
    while (!step(64).done) { /* run to completion */ }
    return result();
  }

  // intermediate values for one pixel, for the test harness
  function debug(rgba, w, h, opts, px, py) {
    prepare(rgba, w, h, Object.assign({ rate: 1 }, opts || {}));
    const dims = P.dims;
    M.row_features(py, px, 1, 1, S.hint, dims[0], P.feat, P.s9);
    const feat = Array.from(new Float32Array(MEM.buffer, P.feat, dims[0]));
    let cur = P.feat, curDim = dims[0], a = P.a, b = P.b;
    for (let layer = 0; layer < dims.length - 1; layer++) {
      const rows = dims[layer + 1];
      M.matmul_simd(cur, 1, curDim, P.tw[layer][0], P.tw[layer][1], a, rows);
      M.leaky_inplace(a, rows);
      cur = a; curDim = rows;
      const t = a; a = b; b = t;
    }
    M.matmul_simd(cur, 1, curDim, P.pow, P.pob, P.out3, 3);
    return {
      g: Array.from(S.g), s9: Array.from(S.s9), gate: S.gate,
      desc: feat.slice(0, META.dim),
      chroma: feat.slice(META.dim, META.dim + 27),
      local: feat.slice(META.dim + 27, META.dim + 27 + 48),
      logits: Array.from(new Float32Array(MEM.buffer, P.out3, 3)),
    };
  }

  // ---- worker pool ---------------------------------------------------------
  //
  // Each worker runs this same core on its own WebAssembly instance, with its own copy of the image
  // and pyramid, over one band of lattice rows. Rows are independent (a pixel's features come from
  // the input image, not from other output pixels), so a band split gives the same numbers as one
  // thread; the only shared state is the coarse buffer the main thread fills in.

  let POOL = null, LAST_ERROR = null;

  function poolSize() { return POOL ? POOL.workers.length : 0; }

  function stopThreads() {
    if (!POOL) return;
    for (const w of POOL.workers) { try { w.terminate(); } catch (e) { /* already gone */ } }
    POOL = null;
  }

  function ask(worker, msg) {
    return new Promise((resolve, reject) => {
      worker.onmessage = (e) => resolve(e.data);
      worker.onerror = (e) => reject(new Error("worker: " + ((e && e.message) || "failed")));
      worker.postMessage(msg);
    });
  }

  async function startThreads(n) {
    stopThreads();
    const src = globalThis.PBR_WORKER_SRC;
    if (typeof Worker === "undefined" || !src) return 0;
    init();
    const count = Math.max(1, Math.min(n | 0, 32));
    const blob = new Blob([globalThis.PBR_CORE_SRC + "\n" + src], { type: "application/javascript" });
    const url = URL.createObjectURL(blob);
    const workers = [];
    try {
      for (let i = 0; i < count; i++) {
        const w = new Worker(url);
        const hello = await ask(w, { type: "init", weights: W, wasm: globalThis.PBR_WASM || null });
        if (!hello || hello.type !== "ready" || !hello.wasm) throw new Error("worker has no kernels");
        workers.push(w);
      }
    } catch (e) {
      for (const w of workers) { try { w.terminate(); } catch (e2) { /* already gone */ } }
      URL.revokeObjectURL(url);
      LAST_ERROR = String((e && e.message) || e);
      if (typeof console !== "undefined") console.warn("worker pool failed:", LAST_ERROR);
      return 0;
    }
    URL.revokeObjectURL(url);
    POOL = { workers };
    return workers.length;
  }

  function strips(count, nh) {
    const out = [];
    for (let i = 0; i < count; i++) {
      out.push([Math.floor(i * nh / count), Math.floor((i + 1) * nh / count)]);
    }
    return out;
  }

  async function prepareThreaded(rgba, w, h, opts) {
    const o = opts || {};
    if (!POOL) return prepare(rgba, w, h, opts);
    const rate = o.rate || 1;
    const nh = Math.ceil(h / rate), nw = Math.ceil(w / rate);
    const bands = strips(POOL.workers.length, nh);
    const infos = await Promise.all(POOL.workers.map((wk, i) => ask(wk, {
      type: "prepare", rgba: new Uint8Array(rgba), w, h, mode: o.mode,
      hint: o.hint === undefined ? 0.5 : o.hint, rate, strip: bands[i],
    }).then((x) => {
      if (!x || x.type !== "prepared") throw new Error("worker did not prepare");
      return x;
    })));
    const info = infos[0];
    for (const x of infos) {
      // the statistics are whole-image, so every worker must agree on them
      if (x.rows !== info.rows || x.cols !== info.cols || Math.abs(x.gate - info.gate) > 1e-6) {
        throw new Error("workers disagree on the image statistics");
      }
    }
    const hint = o.hint === undefined ? 0.5 : o.hint;
    S = { w, h, mode: o.mode || "circular", hint, rate, nw: info.cols, nh: info.rows,
          g: null, s9: info.stats, gate: info.gate,
          coarse: new Float32Array(info.cols * info.rows * 3),
          bands, next: bands.map(b => b[0]), row: 0, end: info.rows, threaded: true };
    return { cols: info.cols, rows: info.rows, gate: info.gate, stats: info.stats,
             kernels: true, threads: POOL.workers.length };
  }

  async function stepThreaded(maxRows) {
    if (!S) throw new Error("prepare() first");
    if (!S.threaded || !POOL) return step(maxRows);
    const per = Math.max(1, maxRows | 0);
    const nw = S.nw;
    const got = await Promise.all(POOL.workers.map((wk, i) => {
      const band = S.bands[i], start = S.next[i];
      const count = Math.min(per, band[1] - start);
      if (count <= 0) return Promise.resolve(null);
      return ask(wk, { type: "run", count }).then(d => {
        if (!d || d.type !== "rows") throw new Error("worker did not return rows");
        return { y0: start, data: d.data };
      });
    }));
    let done = 0;
    for (let i = 0; i < got.length; i++) {
      const r = got[i];
      if (r && r.data && r.data.length) {
        const count = r.data.length / (nw * 3);
        S.coarse.set(r.data, r.y0 * nw * 3);
        S.next[i] = r.y0 + count;
      }
      done += S.next[i] - S.bands[i][0];
    }
    const total = S.nh;
    return { done: done >= total, progress: done / total, row: done, rows: total };
  }

  // Swap to another weight set. init() latches W on its first call and the worker pool copies the weights
  // it was started with, so both have to be cleared or the new set is silently ignored.
  function setWeights(w){ stopThreads(); W = null; META = null; globalThis.PBR_WEIGHTS = w; return init(); }

  globalThis.PBR = { init, setWeights, prepare, step, result, lattice, infer, debug,
                     get META() { return META; },
                     get lastError() { return LAST_ERROR; },
                     poolSize, startThreads, stopThreads, prepareThreaded, stepThreaded };
})();
