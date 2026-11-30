// Smoke test of the streaming API the page uses: prepare / step / lattice / result.
import fs from "fs";

const [corePath, weightsPath, rawPath, W, H] = process.argv.slice(2);
const w = parseInt(W, 10), h = parseInt(H, 10);
globalThis.PBR_WEIGHTS = JSON.parse(fs.readFileSync(weightsPath, "utf8"));
const wasmPath = weightsPath.replace(/\.json$/, ".wasm");
if (fs.existsSync(wasmPath)) globalThis.PBR_WASM = new Uint8Array(fs.readFileSync(wasmPath));
new Function(fs.readFileSync(corePath, "utf8"))();
const rgba = new Uint8Array(fs.readFileSync(rawPath));
console.log("engine:", globalThis.PBR.init().wasm ? "wasm" : "js");

const plan = globalThis.PBR.prepare(rgba, w, h, { mode: "circular", hint: 1.0, rate: 2 });
console.log("lattice", plan.cols, "x", plan.rows, "gate", plan.gate.toFixed(3),
  "stats", plan.stats.slice(0, 3).map(v => v.toFixed(3)).join(","));

let steps = 0, res = null;
do {
  res = globalThis.PBR.step(3);
  steps++;
  const lat = globalThis.PBR.lattice();
  if (steps === 1) console.log("first step:", JSON.stringify({ row: lat.row, done: lat.done,
    cols: lat.cols, rows: lat.rows, len: lat.data.length }));
} while (!res.done);
console.log("steps taken:", steps, "progress", res.progress.toFixed(3));

const out = globalThis.PBR.result();
let nans = 0, mean = 0;
for (let i = 0; i < out.metalness.length; i++) {
  const v = out.metalness[i];
  if (Number.isNaN(v)) nans++; else mean += v;
}
console.log("result:", out.w, "x", out.h, "rate", out.rate, "NaNs", nans,
  "metalness mean", (mean / (out.w * out.h)).toFixed(3));
console.log(nans === 0 && out.roughness.length === w * h ? "STREAMING OK" : "STREAMING FAILED");
process.exit(nans === 0 ? 0 : 1);
