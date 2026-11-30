// Kernel test: drive pbr_kernels.wasm directly and compare one pixel's features with PyTorch.
//
//   node test_kernels.mjs <weights.json> <wasm> <crop.rgba> <w> <h> <expected_feat.json>
//
// Mirrors exactly what core.js does at prepare() time, so a pass here means the kernels are correct
// independently of the page.

import fs from "fs";

const [weightsPath, wasmPath, rawPath, W, H, expectedPath] = process.argv.slice(2);
const w = parseInt(W, 10), h = parseInt(H, 10);
const WJ = JSON.parse(fs.readFileSync(weightsPath, "utf8"));
const META = WJ.meta;
const EXT = META.ext;

function b64f32(b64) {
  const bin = atob(b64);
  const bytes = new Uint8Array(bin.length);
  for (let i = 0; i < bin.length; i++) bytes[i] = bin.charCodeAt(i);
  return new Float32Array(bytes.buffer);
}

const inst = new WebAssembly.Instance(new WebAssembly.Module(new Uint8Array(fs.readFileSync(wasmPath))), {});
const M = inst.exports;
const MEM = M.memory;

let total = 0;
function af(n) { const p = M.alloc(n * 4); total = Math.max(total, p + n * 4); return p; }
function need(end) { if (end > MEM.buffer.byteLength) MEM.grow(Math.ceil((end - MEM.buffer.byteLength) / 65536) + 1); }
function putF(arr, p) { need(p + arr.length * 4); new Float32Array(MEM.buffer, p, arr.length).set(arr); }
function putI(arr, p) { need(p + arr.length * 4); new Int32Array(MEM.buffer, p, arr.length).set(arr); }
function getF(p, n) { need(p + n * 4); return Array.from(new Float32Array(MEM.buffer, p, n)); }

M.reset_all();
const pImg = af(w * h);
need(pImg + w * h * 4);
new Uint8Array(MEM.buffer, pImg, w * h * 4).set(new Uint8Array(fs.readFileSync(rawPath)));
M.set_image(pImg, w, h, 0, EXT);
M.build_pyramid();

// tables
const offs = new Int32Array(META.offsets.length * 2);
META.offsets.forEach((o, i) => { offs[2 * i] = o[0]; offs[2 * i + 1] = o[1]; });
const pOff = af(offs.length); putI(offs, pOff);
const pStart = af(9); putI(new Int32Array(META.level_start), pStart);
const pCount = af(9); putI(new Int32Array(META.level_count), pCount);
const pZero = af(9); putI(new Int32Array(META.zero_slot), pZero);

// conv weights + batchnorm
const c1 = b64f32(WJ.conv1), c2 = b64f32(WJ.conv2);
const pC1 = af(c1.length); putF(c1, pC1);
const pC2 = af(c2.length); putF(c2, pC2);
function bnParts(bn) {
  const p = {};
  for (const k of ["w", "b", "m", "v"]) { const a = b64f32(bn[k]); const q = af(a.length); putF(a, q); p[k] = q; }
  return p;
}
const bn1 = bnParts(WJ.bn1), bn2 = bnParts(WJ.bn2);
M.set_conv(1, pC1, 3, 12, bn1.w, bn1.b, bn1.m, bn1.v, WJ.bn1.eps);
M.set_conv(2, pC2, 12, 12, bn2.w, bn2.b, bn2.m, bn2.v, WJ.bn2.eps);
M.set_tables(pOff, pStart, pCount, pZero, w, h, EXT);

const expected = JSON.parse(fs.readFileSync(expectedPath, "utf8"));
const pFeat = af(META.in_trunk);
M.row_features(expected.py, expected.px, 1, 1, 0.5, META.in_trunk, pFeat);
const got = getF(pFeat, META.in_trunk);

const want = expected.feat;
function section(name, a, b) {
  let maxd = 0, at = -1;
  for (let i = 0; i < a.length; i++) {
    const d = Math.abs(a[i] - b[i]);
    if (d > maxd) { maxd = d; at = i; }
  }
  console.log(`  ${name.padEnd(10)} max|diff| ${maxd.toFixed(6)}` +
    (at >= 0 ? `  at ${at}: got ${a[at].toFixed(4)} want ${b[at].toFixed(4)}` : ""));
  return maxd;
}

console.log(`pixel (${expected.px},${expected.py}), ext ${M.ext_w()}x${M.ext_h()}, ` +
  `levels ${[0,1,2,3].map(k => M.level_w(k) + "x" + M.level_h(k)).join(" ")}`);
const d1 = section("descriptor", got.slice(0, 672), want.slice(0, 672));
const d2 = section("chroma", got.slice(672, 699), want.slice(672, 699));
const d3 = section("local", got.slice(699, 747), want.slice(699, 747));
const worst = Math.max(d1, d2, d3);
if (worst > 2e-3) {
  console.log('local got :', got.slice(699, 747).map(v => v.toFixed(3)).join(' '));
  console.log('local want:', want.slice(699, 747).map(v => v.toFixed(3)).join(' '));
}
console.log(worst < 2e-3 ? "KERNELS OK" : "KERNELS FAILED");
process.exit(worst < 2e-3 ? 0 : 1);
