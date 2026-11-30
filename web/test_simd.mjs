// Verify matmul_simd against matmul_batch (scalar reference), then time both.
import fs from "fs";

const inst = new WebAssembly.Instance(
  new WebAssembly.Module(new Uint8Array(fs.readFileSync("pbr_kernels.wasm"))), {});
const M = inst.exports, MEM = M.memory;
console.log("has matmul_simd:", typeof M.matmul_simd === "function");

function need(end) {
  if (end > MEM.buffer.byteLength) MEM.grow(Math.ceil((end - MEM.buffer.byteLength) / 65536) + 1);
}
function allocF(n) { const p = M.alloc(n * 4); need(p + n * 4); return p; }

const N = 32, IN = 756, OUT = 192;
const x = new Float32Array(N * IN);
for (let i = 0; i < x.length; i++) x[i] = Math.sin(i * 0.37) * 0.5;
const wRow = new Float32Array(OUT * IN);       // [o][i]
for (let i = 0; i < wRow.length; i++) wRow[i] = Math.cos(i * 0.11) * 0.1;
const wT = new Float32Array(IN * OUT);         // [i][o]
for (let o = 0; o < OUT; o++)
  for (let i = 0; i < IN; i++) wT[i * OUT + o] = wRow[o * IN + i];
const b = new Float32Array(OUT);
for (let o = 0; o < OUT; o++) b[o] = Math.sin(o) * 0.05;

const pX = allocF(x.length); new Float32Array(MEM.buffer, pX, x.length).set(x);
const pW = allocF(wRow.length); new Float32Array(MEM.buffer, pW, wRow.length).set(wRow);
const pWT = allocF(wT.length); new Float32Array(MEM.buffer, pWT, wT.length).set(wT);
const pB = allocF(b.length); new Float32Array(MEM.buffer, pB, b.length).set(b);
const pO1 = allocF(N * OUT), pO2 = allocF(N * OUT);

M.matmul_batch(pX, N, IN, pW, pB, pO1, OUT);
M.matmul_simd(pX, N, IN, pWT, pB, pO2, OUT);
const a = new Float32Array(MEM.buffer, pO1, N * OUT);
const c = new Float32Array(MEM.buffer, pO2, N * OUT);
let maxd = 0;
for (let i = 0; i < a.length; i++) maxd = Math.max(maxd, Math.abs(a[i] - c[i]));
console.log(`max |scalar - simd| = ${maxd.toExponential(3)}`);

for (const [name, fn] of [["matmul_batch", () => M.matmul_batch(pX, N, IN, pW, pB, pO1, OUT)],
                          ["matmul_simd ", () => M.matmul_simd(pX, N, IN, pWT, pB, pO2, OUT)]]) {
  const t0 = Date.now();
  for (let r = 0; r < 20; r++) fn();
  const ms = (Date.now() - t0) / 20;
  console.log(`${name}: ${ms.toFixed(2)} ms for ${N} x ${IN} x ${OUT}  -> ` +
    `${(N * IN * OUT / (ms / 1000) / 1e9).toFixed(2)} GMAC/s`);
}
