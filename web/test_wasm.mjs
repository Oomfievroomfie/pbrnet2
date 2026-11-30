// Verify the compiled kernel in node before embedding it.
import fs from "fs";
const bytes = new Uint8Array(fs.readFileSync("matmul.wasm"));
const module = new WebAssembly.Module(bytes);
const instance = new WebAssembly.Instance(module, {});
const e = instance.exports;
console.log("exports:", Object.keys(e).join(", "));

const mem = e.memory;
function f32(ptr, n) { return new Float32Array(mem.buffer, ptr, n); }

const HIN = 5, HOUT = 3;
const hin = [1, -2, 0.5, 3, 0.25];
const w = [];
for (let i = 0; i < HOUT * HIN; i++) w.push((i % 7) * 0.1 - 0.3);
const b = [0.1, -0.2, 0.05];

const p_hin = 0, p_w = 64, p_b = 512, p_out = 640;
f32(p_hin, HIN).set(hin);
f32(p_w, HOUT * HIN).set(w);
f32(p_b, HOUT).set(b);
e.matmul(p_hin, HIN, p_w, p_b, p_out, HOUT);
const got = Array.from(f32(p_out, HOUT));

const want = [];
for (let i = 0; i < HOUT; i++) {
  let v = b[i];
  for (let j = 0; j < HIN; j++) v += w[i * HIN + j] * hin[j];
  want.push(v);
}
console.log("wasm  ", got.map(x => x.toFixed(6)).join(" "));
console.log("js ref", want.map(x => x.toFixed(6)).join(" "));
console.log("max |diff|", Math.max(...got.map((x, i) => Math.abs(x - want[i]))));

const n = 2;
const pin = 1024, pout2 = 2048;
f32(pin, n * HIN).set([...hin, ...hin]);
e.matmul_batch(pin, n, HIN, p_w, p_b, pout2, HOUT);
const gotb = Array.from(f32(pout2, n * HOUT));
console.log("batch first vector max |diff|",
  Math.max(...gotb.slice(0, HOUT).map((x, i) => Math.abs(x - want[i]))));
