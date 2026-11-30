// core.js - the whole inference pipeline for the generated page and for the node test harness.
//
// Reads globalThis.PBR_WEIGHTS (from work/gen_web.py) and, if present, globalThis.PBR_WASM (the
// compiled matmul kernel). Numerical order matches the PyTorch model: rows-then-columns in the phase-0
// upsample, LeakyReLU(0.1) in the trunk, batch norm at eval, 1.2*sigmoid(x)-0.1 on the output, and the
// manual-hint override on the image-level gate.
//
// Feature layout, exactly as the model sees it (756 = 672 + 27 + 48 + 9):
//   0..671    descriptor: hint in slots 0..2, then 223 RGB samples in level order
//   672..698  chroma (27)
//   699..746  local operator over the 9x9 fine grid (48)
//   747..755  nine output statistics from the statistics head (statistics of the whole image)
// The 54 whole-image statistics are *not* in the trunk - they feed the gate only, with the hint.

(function () {
  "use strict";

  const W = globalThis.PBR_WEIGHTS;
  const META = W.meta;
  const EXT = META.ext;
  const DIM = META.dim;
  const OFF = META.offsets, LSTART = META.level_start, LCOUNT = META.level_count, ZERO = META.zero_slot;

  function b64f32(b64) {
    const bin = atob(b64);
    const bytes = new Uint8Array(bin.length);
    for (let i = 0; i < bin.length; i++) bytes[i] = bin.charCodeAt(i);
    return new Float32Array(bytes.buffer);
  }
  function leaky(x) { return x > 0 ? x : 0.1 * x; }
  function sigmoid(x) { return 1 / (1 + Math.exp(-x)); }

  let L = null, WASM = null, EMEM = null;

  // ---------------------------------------------------------------- decode
  function decode() {
    const trunk = W.trunk.map(o => {
      const w = b64f32(o.w), b = b64f32(o.b);
      return { w, b, cols: w.length / b.length, rows: b.length };
    });
    const outW = b64f32(W.out.w), outB = b64f32(W.out.b);
    L = {
      trunk,
      out: { w: outW, b: outB, cols: outW.length / outB.length },
      gate1: (() => { const w = b64f32(W.gate1.w), b = b64f32(W.gate1.b); return { w, b, cols: w.length / b.length }; })(),
      gate2: (() => { const w = b64f32(W.gate2.w), b = b64f32(W.gate2.b); return { w, b, cols: w.length / b.length }; })(),
      conv1: b64f32(W.conv1),
      conv2: b64f32(W.conv2),
      bn1: { w: b64f32(W.bn1.w), b: b64f32(W.bn1.b), m: b64f32(W.bn1.m), v: b64f32(W.bn1.v), eps: W.bn1.eps },
      bn2: { w: b64f32(W.bn2.w), b: b64f32(W.bn2.b), m: b64f32(W.bn2.m), v: b64f32(W.bn2.v), eps: W.bn2.eps },
      stat: {
        mu: b64f32(W.stat.mu), sd: b64f32(W.stat.sd), zmu: b64f32(W.stat.zmu),
        w0: b64f32(W.stat.w0), b0: b64f32(W.stat.b0),
        w1: b64f32(W.stat.w1), b1: b64f32(W.stat.b1),
        w2: b64f32(W.stat.w2), b2: b64f32(W.stat.b2),
      },
    };
    if (globalThis.PBR_WASM && globalThis.PBR_WASM.length) {
      try {
        const inst = new WebAssembly.Instance(new WebAssembly.Module(globalThis.PBR_WASM), {});
        WASM = inst.exports;
        EMEM = WASM.memory;
      } catch (e) { WASM = null; }
    }
  }

  // ---------------------------------------------------------------- geometry
  // All planes are channel-planar: [R (w*h)] [G] [B]. Every padding step must carry all three.
  function padDim(src, w, h, dim, n, mode) {
    if (dim === 0) {
      const nh = h + n, op = w * h, np_ = w * nh;
      const out = new Float32Array(3 * np_);
      for (let ch = 0; ch < 3; ch++) {
        const sb = ch * op, db = ch * np_;
        out.set(src.subarray(sb, sb + op), db);
        for (let r = 0; r < n; r++) {
          const srow = mode === "circular" ? ((r % h) + h) % h : h - 1;
          out.set(src.subarray(sb + w * srow, sb + w * srow + w), db + w * (h + r));
        }
      }
      return { planes: out, w, h: nh };
    }
    const nw = w + n, op = w * h, np_ = nw * h;
    const out = new Float32Array(3 * np_);
    for (let ch = 0; ch < 3; ch++) {
      const sb = ch * op, db = ch * np_;
      for (let y = 0; y < h; y++) {
        for (let x = 0; x < w; x++) out[db + y * nw + x] = src[sb + y * w + x];
        for (let r = 0; r < n; r++) {
          const sx = mode === "circular" ? ((r % w) + w) % w : w - 1;
          out[db + y * nw + w + r] = src[sb + y * w + sx];
        }
      }
    }
    return { planes: out, w: nw, h };
  }

  function buildExtended(rgba, w, h, mode) {
    const ew = w + 2 * EXT, eh = h + 2 * EXT, plane = ew * eh;
    const planes = new Float32Array(3 * plane);
    for (let y = 0; y < eh; y++) {
      let sy = y - EXT;
      sy = mode === "circular" ? ((sy % h) + h) % h : Math.min(h - 1, Math.max(0, sy));
      for (let x = 0; x < ew; x++) {
        let sx = x - EXT;
        sx = mode === "circular" ? ((sx % w) + w) % w : Math.min(w - 1, Math.max(0, sx));
        const s = (sy * w + sx) * 4, d = y * ew + x;
        planes[d] = rgba[s] / 255;
        planes[plane + d] = rgba[s + 1] / 255;
        planes[2 * plane + d] = rgba[s + 2] / 255;
      }
    }
    return { planes, w: ew, h: eh };
  }

  function down2(cur, mode) {
    let { planes, w, h } = cur;
    if (h % 2) ({ planes, w, h } = padDim(planes, w, h, 0, 1, mode));
    if (w % 2) ({ planes, w, h } = padDim(planes, w, h, 1, 1, mode));
    ({ planes, w, h } = padDim(planes, w, h, 0, 2, mode));
    ({ planes, w, h } = padDim(planes, w, h, 1, 2, mode));
    const ow = w >> 1, oh = h >> 1, op = ow * oh, ip = w * h;
    const out = new Float32Array(3 * op);
    for (let ch = 0; ch < 3; ch++) {
      const sb = ch * ip, db = ch * op;
      for (let y = 0; y < oh; y++) {
        for (let x = 0; x < ow; x++) {
          const a = (2 * y) * w + 2 * x;
          out[db + y * ow + x] =
            0.25 * (planes[sb + a] + planes[sb + a + 1] + planes[sb + a + w] + planes[sb + a + w + 1]);
        }
      }
    }
    return { planes: out, w: ow, h: oh };
  }

  function up2(cur, tw, th) {
    const { planes, w, h } = cur;
    const mh = h - 1, hh = 2 * mh;
    const mid = new Float32Array(3 * w * hh);
    for (let ch = 0; ch < 3; ch++) {
      const sb = ch * w * h, db = ch * w * hh;
      for (let y = 0; y < mh; y++) {
        for (let x = 0; x < w; x++) {
          const a = planes[sb + y * w + x], b = planes[sb + (y + 1) * w + x];
          mid[db + (2 * y) * w + x] = a;
          mid[db + (2 * y + 1) * w + x] = 0.5 * (a + b);
        }
      }
    }
    const mw = w - 1, ow = 2 * mw;
    if (th > hh || tw > ow) throw new Error("up2 target larger than the interpolation produces");
    const out = new Float32Array(3 * tw * th);
    for (let ch = 0; ch < 3; ch++) {
      const sb = ch * w * hh, db = ch * tw * th;
      for (let y = 0; y < th; y++) {
        for (let x = 0; x < tw; x++) {
          const j = x >> 1;
          const a = mid[sb + y * w + j];
          out[db + y * tw + x] = (x & 1) ? 0.5 * (a + mid[sb + y * w + j + 1]) : a;
        }
      }
    }
    return { planes: out, w: tw, h: th };
  }

  function buildPyramid(rgba, w, h, mode) {
    const ext = buildExtended(rgba, w, h, mode);
    const ds = [];
    let cur = ext;
    for (let k = 1; k <= 8; k++) {
      const dk = down2(cur, mode);
      ds.push(dk);
      if (k < 8) cur = up2(dk, ext.w, ext.h);
    }
    return { ext, ds };
  }

  function fetchLevel(p, k, fy, fx, out3) {
    if (k === 0) {
      const { planes, w } = p.ext, n = w * p.ext.h, idx = fy * w + fx;
      out3[0] = planes[idx]; out3[1] = planes[n + idx]; out3[2] = planes[2 * n + idx];
      return;
    }
    const { planes, w, h } = p.ds[k - 1];
    const iy = fy >> 1, ix = fx >> 1;
    const wy = (fy & 1) ? 0.5 : 0, wx = (fx & 1) ? 0.5 : 0;
    const iy1 = Math.min(iy + 1, h - 1), ix1 = Math.min(ix + 1, w - 1);
    const n = w * h;
    const a = iy * w + ix, b = iy * w + ix1, c = iy1 * w + ix, d = iy1 * w + ix1;
    for (let ch = 0; ch < 3; ch++) {
      const base = ch * n;
      const left = wy ? 0.5 * (planes[base + a] + planes[base + c]) : planes[base + a];
      const right = wy ? 0.5 * (planes[base + b] + planes[base + d]) : planes[base + b];
      out3[ch] = wx ? 0.5 * (left + right) : left;
    }
  }

  // ---------------------------------------------------------------- statistics
  function imageStats(p, w, h) {
    const out = new Float32Array(54);
    const tmp = new Float32Array(3);
    const n = w * h;
    for (let k = 0; k <= 8; k++) {
      let s0 = 0, s1 = 0, s2 = 0, q0 = 0, q1 = 0, q2 = 0;
      for (let y = 0; y < h; y++) {
        for (let x = 0; x < w; x++) {
          fetchLevel(p, k, y + EXT, x + EXT, tmp);
          s0 += tmp[0]; s1 += tmp[1]; s2 += tmp[2];
          q0 += tmp[0] * tmp[0]; q1 += tmp[1] * tmp[1]; q2 += tmp[2] * tmp[2];
        }
      }
      const sums = [s0, s1, s2], quads = [q0, q1, q2];
      for (let ch = 0; ch < 3; ch++) {
        const mean = sums[ch] / n;
        const sd = Math.sqrt(Math.max(quads[ch] / n - mean * mean, 0));
        out[6 * k + ch] = mean;
        out[6 * k + 3 + ch] = Math.max(sd, 1e-4);
      }
    }
    return out;
  }

  function statHead(g) {
    const S = L.stat;
    const t = new Float32Array(32);
    for (let i = 0; i < 32; i++) {
      let v = S.b0[i];
      const q = i * 54;
      for (let j = 0; j < 54; j++) v += S.w0[q + j] * ((g[j] - S.mu[j]) / S.sd[j]);
      t[i] = Math.tanh(v);
    }
    const u = new Float32Array(16);
    for (let i = 0; i < 16; i++) {
      let v = S.b1[i];
      const q = i * 32;
      for (let j = 0; j < 32; j++) v += S.w1[q + j] * t[j];
      u[i] = Math.tanh(v);
    }
    const s9 = new Float32Array(9);
    for (let i = 0; i < 9; i++) {
      let v = S.b2[i] + S.zmu[i];
      const q = i * 16;
      for (let j = 0; j < 16; j++) v += S.w2[q + j] * u[j];
      s9[i] = i < 3 ? 1 / (1 + Math.exp(-v)) : Math.exp(v);
    }
    return s9;
  }

  // ---------------------------------------------------------------- local operator
  const h1 = new Float32Array(12 * 49);
  const h2 = new Float32Array(12 * 25);
  function bnChannels(x, nch, stride, layer) {
    for (let c = 0; c < nch; c++) {
      const inv = 1 / Math.sqrt(layer.v[c] + layer.eps);
      const g = layer.w[c], b = layer.b[c], m = layer.m[c];
      for (let i = 0; i < stride; i++) {
        const o = c * stride + i;
        x[o] = (x[o] - m) * inv * g + b;
      }
    }
  }
  function localOp(desc, out, outOff) {
    for (let o = 0; o < 12; o++) {
      for (let y = 0; y < 7; y++) {
        for (let x = 0; x < 7; x++) {
          let v = 0;
          for (let c = 0; c < 3; c++) {
            const wr = (o * 3 + c) * 9;
            for (let ky = 0; ky < 3; ky++) {
              for (let kx = 0; kx < 3; kx++) {
                v += L.conv1[wr + ky * 3 + kx] * desc[3 + ((y + ky) * 9 + (x + kx)) * 3 + c];
              }
            }
          }
          h1[o * 49 + y * 7 + x] = v;
        }
      }
    }
    bnChannels(h1, 12, 49, L.bn1);
    for (let i = 0; i < 12 * 49; i++) h1[i] = h1[i] > 0 ? h1[i] : 0;   // relu, not leaky
    for (let o = 0; o < 12; o++) {
      for (let y = 0; y < 5; y++) {
        for (let x = 0; x < 5; x++) {
          let v = 0;
          for (let c = 0; c < 12; c++) {
            const wr = (o * 12 + c) * 9;
            for (let ky = 0; ky < 3; ky++) {
              for (let kx = 0; kx < 3; kx++) {
                v += L.conv2[wr + ky * 3 + kx] * h1[c * 49 + (y + ky) * 7 + (x + kx)];
              }
            }
          }
          h2[o * 25 + y * 5 + x] = v;
        }
      }
    }
    bnChannels(h2, 12, 25, L.bn2);
    for (let i = 0; i < 12 * 25; i++) h2[i] = h2[i] > 0 ? h2[i] : 0;   // relu, not leaky
    for (let o = 0; o < 12; o++) {
      const c1 = h1[o * 49 + 3 * 7 + 3];
      out[outOff + o] = c1;
      out[outOff + 12 + o] = h2[o * 25 + 2 * 5 + 2];
      let mad = 0, mean = 0;
      for (let i = 0; i < 49; i++) {
        const v = h1[o * 49 + i];
        mad += Math.abs(v - c1);
        mean += v;
      }
      out[outOff + 24 + o] = mad / 49;
      out[outOff + 36 + o] = mean / 49;
    }
  }

  // ---------------------------------------------------------------- features for one pixel
  const tmp3 = new Float32Array(3);
  function buildFeatures(p, x, y, w, h, mode, hint, feat) {
    feat[0] = hint; feat[1] = hint; feat[2] = hint;
    let idx = 3;
    const centres = feat.centres;
    for (let k = 0; k <= 8; k++) {
      const start = LSTART[k], count = LCOUNT[k];
      for (let i = 0; i < count; i++) {
        const dy = OFF[start + i][0], dx = OFF[start + i][1];
        let yy = y + dy, xx = x + dx;
        if (mode === "circular") {
          yy = ((yy % h) + h) % h;
          xx = ((xx % w) + w) % w;
        } else {
          yy = Math.min(h - 1, Math.max(0, yy));
          xx = Math.min(w - 1, Math.max(0, xx));
        }
        fetchLevel(p, k, yy + EXT, xx + EXT, tmp3);
        feat[idx++] = tmp3[0]; feat[idx++] = tmp3[1]; feat[idx++] = tmp3[2];
        if (LSTART[k] + i === ZERO[k]) {   // ZERO holds the index within the 223-sample list
          centres[3 * k] = tmp3[0]; centres[3 * k + 1] = tmp3[1]; centres[3 * k + 2] = tmp3[2];
        }
      }
    }
    for (let k = 0; k <= 8; k++) {
      const r = centres[3 * k], g = centres[3 * k + 1], b = centres[3 * k + 2];
      feat[DIM + 3 * k] = Math.max(r, g, b) - Math.min(r, g, b);
      feat[DIM + 3 * k + 1] = r - b;
      feat[DIM + 3 * k + 2] = g - b;
    }
  }

  // ---------------------------------------------------------------- trunk, batched
  function denseBatch(feat, n, inDim, off, layer, out) {
    const rows = layer.rows, cols = layer.cols, w = layer.w, b = layer.b;
    if (WASM && globalThis.PBR_USE_WASM !== false) {
      const needBytes = (n * cols + rows * cols + rows + n * rows) * 4 + 65536;
      const pages = Math.ceil(needBytes / 65536);
      if (EMEM.buffer.byteLength < pages * 65536) EMEM.grow(pages - EMEM.buffer.byteLength / 65536);
      const buf = EMEM.buffer;
      let pIn = 0;
      if (n * cols > 0) {
        const src = new Float32Array(buf, pIn, n * cols);
        for (let p = 0; p < n; p++) src.set(feat.subarray(p * inDim + off, p * inDim + off + cols), p * cols);
      }
      const pW = n * cols * 4;
      new Float32Array(buf, pW, w.length).set(w);
      const pB = pW + w.length * 4;
      new Float32Array(buf, pB, b.length).set(b);
      const pOut = pB + b.length * 4;
      WASM.matmul_batch(pIn, n, cols, pW, pB, pOut, rows);
      const res = new Float32Array(buf, pOut, n * rows).slice();
      for (let p = 0; p < n; p++) {
        const base = p * rows;
        for (let i = 0; i < rows; i++) out[p * rows + i] = leaky(res[base + i]);
      }
      return out;
    }
    for (let p = 0; p < n; p++) {
      const src = p * inDim + off, dst = p * rows;
      for (let i = 0; i < rows; i++) {
        let v = b[i];
        const q = i * cols;
        for (let j = 0; j < cols; j++) v += w[q + j] * feat[src + j];
        out[dst + i] = leaky(v);
      }
    }
    return out;
  }

  function runTrunk(feat, n) {
    const dims = [META.in_trunk, ...META.hidden];
    let cur = feat, curDim = META.in_trunk, curN = n;
    for (let layer = 0; layer < dims.length - 1; layer++) {
      const rows = dims[layer + 1];
      const out = new Float32Array(curN * rows);
      denseBatch(cur, curN, curDim, 0, L.trunk[layer], out);
      cur = out; curDim = rows;
    }
    const out3 = new Float32Array(curN * 3);
    for (let p = 0; p < curN; p++) {
      const src = p * curDim, dst = p * 3;
      for (let i = 0; i < 3; i++) {
        let v = L.out.b[i];
        const q = i * curDim;
        for (let j = 0; j < curDim; j++) v += L.out.w[q + j] * cur[src + j];
        out3[dst + i] = v;
      }
    }
    return out3;
  }

  function gateValue(g, hint, s9) {
    const inp = new Float32Array(META.gate_dim);
    inp.set(g, 0);
    inp[54] = hint;
    inp.set(s9, 55);
    const h = new Float32Array(L.gate1.b.length);
    for (let i = 0; i < h.length; i++) {
      let v = L.gate1.b[i];
      const q = i * inp.length;
      for (let j = 0; j < inp.length; j++) v += L.gate1.w[q + j] * inp[j];
      h[i] = Math.max(0, v);
    }
    let z = L.gate2.b[0];
    const q = 0;
    for (let i = 0; i < h.length; i++) z += L.gate2.w[q * h.length + i] * h[i];
    const learned = sigmoid(z);
    const t = Math.min(1, Math.abs(2 * hint - 1));
    return (1 - t) * learned + t * hint;
  }

  function activate(v) {
    if (META.out_act === "scaled") return Math.min(1, Math.max(0, 1.2 * sigmoid(v) - 0.1));
    if (META.out_act === "sigmoid") return Math.min(1, Math.max(0, sigmoid(v)));
    return Math.min(1, Math.max(0, v));
  }

  // ---------------------------------------------------------------- public API
  function init() {
    if (!L) decode();
    return { wasm: !!WASM, meta: META };
  }

  // prepare() does the per-image work and returns the lattice size; step() processes rows and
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
    for (let j = S.row; j < end; j++) {
      const batch = new Float32Array(nw * META.in_trunk);
      for (let i = 0; i < nw; i++) {
        const px = scratch;
        px.centres = centres;
        buildFeatures(pyr, Math.min(w - 1, i * rate), Math.min(h - 1, j * rate), w, h, mode, hint, px);
        localOp(px, px, DIM + 27);
        px.set(S.s9, DIM + 27 + 48);
        batch.set(px, i * META.in_trunk);
      }
      const px3 = runTrunk(batch, nw);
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

  // the coarse lattice, for the page's progressive preview
  function lattice() {
    if (!S) return null;
    return { cols: S.nw, rows: S.nh, data: S.coarse, row: S.row, done: S.row >= S.nh };
  }

  // whole image in one call, for the test harness and for small images
  function infer(rgba, w, h, opts) {
    prepare(rgba, w, h, opts);
    while (!step(64).done) { /* run to completion */ }
    return result();
  }

  globalThis.PBR = { init, prepare, step, result, lattice, infer, META,
    // intermediate values for one pixel, for the test harness
    debug(rgba, w, h, mode, hint, px, py) {
      if (!L) decode();
      const pyr = buildPyramid(rgba, w, h, mode);
      const g = imageStats(pyr, w, h);
      const s9 = statHead(g);
      const gate = gateValue(g, hint, s9);
      const feat = new Float32Array(META.in_trunk);
      feat.centres = new Float32Array(27);
      buildFeatures(pyr, px, py, w, h, mode, hint, feat);
      localOp(feat, feat, DIM + 27);
      feat.set(s9, DIM + 27 + 48);
      const out3 = runTrunk(feat, 1);
      return {
        g: Array.from(g), s9: Array.from(s9), gate,
        desc: Array.from(feat.subarray(0, DIM)),
        chroma: Array.from(feat.subarray(DIM, DIM + 27)),
        local: Array.from(feat.subarray(DIM + 27, DIM + 27 + 48)),
        logits: Array.from(out3),
        ds0: Array.from(pyr.ds[0].planes.subarray(0, 8)),
        ds0dims: [pyr.ds[0].w, pyr.ds[0].h],
        ds1: Array.from(pyr.ds[1].planes.subarray(0, 8)),
        ds1dims: [pyr.ds[1].w, pyr.ds[1].h],
        extdims: [pyr.ext.w, pyr.ext.h],
      };
    } };
})();
