// NaN-aware comparison: JS pipeline vs the PyTorch reference for a crop.
import fs from "fs";

const [corePath, weightsPath, rawPath, W, H, expectedPath] = process.argv.slice(2);
const w = parseInt(W, 10), h = parseInt(H, 10);
globalThis.PBR_WEIGHTS = JSON.parse(fs.readFileSync(weightsPath, "utf8"));
const wasmPath = weightsPath.replace(/\.json$/, ".wasm");
if (fs.existsSync(wasmPath)) globalThis.PBR_WASM = new Uint8Array(fs.readFileSync(wasmPath));
new Function(fs.readFileSync(corePath, "utf8"))();
console.log("engine:", globalThis.PBR.init().wasm ? "wasm" : "js");

const rgba = new Uint8Array(fs.readFileSync(rawPath));
const expected = JSON.parse(fs.readFileSync(expectedPath, "utf8"));
let worst = 0, bad = 0;
for (const key of Object.keys(expected)) {
  const { mode, hint } = expected[key];
  const t0 = Date.now();
  const res = globalThis.PBR.infer(rgba, w, h, { mode, hint, rate: 1 });
  const ms = Date.now() - t0;
  let maxd = 0, sum = 0, nans = 0, refnans = 0, count = 0, firstNan = -1;
  for (const ch of ["roughness", "ao", "metalness"]) {
    const ref = expected[key][ch];
    for (let i = 0; i < ref.length; i++) {
      const a = res[ch][i], b = ref[i];
      if (Number.isNaN(a)) { nans++; if (firstNan < 0) firstNan = i; }
      if (Number.isNaN(b)) refnans++;
      if (Number.isNaN(a) || Number.isNaN(b)) continue;
      const d = Math.abs(a - b);
      if (d > maxd) maxd = d;
      sum += d;
      count++;
    }
  }
  worst = Math.max(worst, maxd);
  bad += nans + refnans;
  console.log(`${key.padEnd(16)} max|diff| ${maxd.toFixed(6)}  mean|diff| ` +
    `${(sum / Math.max(count, 1)).toFixed(6)}  js NaN ${nans}  ref NaN ${refnans}` +
    `${firstNan >= 0 ? "  first at " + firstNan : ""}  gate ${res.gate.toFixed(4)}  ${ms} ms`);
}
console.log(bad === 0 && worst < 5e-3 ? "PASS: JS matches PyTorch, no NaNs"
                                     : `FAIL: ${bad} NaNs, worst diff ${worst.toFixed(6)}`);
process.exit(bad === 0 && worst < 5e-3 ? 0 : 1);
