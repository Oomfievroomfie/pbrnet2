// Where does the page disagree with PyTorch most, and by how much per channel?
import fs from "node:fs";

const [corePath, weightsPath, rawPath, W, H, expectedPath, key] = process.argv.slice(2);
const w = parseInt(W, 10), h = parseInt(H, 10);
globalThis.PBR_WEIGHTS = JSON.parse(fs.readFileSync(weightsPath, "utf8"));
const wasmPath = weightsPath.replace(/\.json$/, ".wasm");
if (fs.existsSync(wasmPath)) globalThis.PBR_WASM = new Uint8Array(fs.readFileSync(wasmPath));
new Function(fs.readFileSync(corePath, "utf8"))();

const rgba = new Uint8Array(fs.readFileSync(rawPath));
const expected = JSON.parse(fs.readFileSync(expectedPath, "utf8"));
const e = expected[key];
const res = globalThis.PBR.infer(rgba, w, h, { mode: e.mode, hint: e.hint, rate: 1 });
for (const ch of ["roughness", "ao", "metalness"]) {
  const ref = e[ch];
  let worst = 0, at = -1, sum = 0;
  for (let i = 0; i < ref.length; i++) {
    const d = Math.abs(res[ch][i] - ref[i]);
    sum += d;
    if (d > worst) { worst = d; at = i; }
  }
  const y = Math.floor(at / w), x = at % w;
  console.log(`${ch.padEnd(10)} max ${worst.toFixed(6)} at (${x},${y})  js ${res[ch][at].toFixed(6)} ` +
    `ref ${ref[at].toFixed(6)}  mean ${(sum / ref.length).toFixed(8)}  ` +
    `count>1e-3 ${ref.reduce((a, v, i) => a + (Math.abs(res[ch][i] - v) > 1e-3 ? 1 : 0), 0)}`);
  const bad = [];
  for (let i = 0; i < ref.length; i++) if (Math.abs(res[ch][i] - ref[i]) > 1e-3) bad.push([i % w, Math.floor(i / w)]);
  if (bad.length) console.log(`           worst pixels: ${bad.slice(0, 20).map(p => `(${p[0]},${p[1]})`).join(" ")}`);
}
