// Isolate the batched trunk: same crop, WASM on vs off.
import fs from "fs";

const [corePath, weightsPath, rawPath, W, H] = process.argv.slice(2);
const w = parseInt(W, 10), h = parseInt(H, 10);
globalThis.PBR_WEIGHTS = JSON.parse(fs.readFileSync(weightsPath, "utf8"));
const wasmPath = weightsPath.replace(/\.json$/, ".wasm");
if (fs.existsSync(wasmPath)) globalThis.PBR_WASM = new Uint8Array(fs.readFileSync(wasmPath));
new Function(fs.readFileSync(corePath, "utf8"))();
const rgba = new Uint8Array(fs.readFileSync(rawPath));
globalThis.PBR.init();

for (const useWasm of [false, true]) {
  globalThis.PBR_USE_WASM = useWasm;
  const res = globalThis.PBR.infer(rgba, w, h, { mode: "circular", hint: 0.5, rate: 1 });
  let nans = 0, first = -1, sum = 0, n = 0;
  for (let i = 0; i < res.metalness.length; i++) {
    const v = res.metalness[i];
    if (Number.isNaN(v)) { nans++; if (first < 0) first = i; } else { sum += v; n++; }
  }
  console.log(`wasm=${useWasm}: metalness NaN ${nans}/${res.metalness.length}, first ${first}, ` +
    `mean of finite ${(sum / Math.max(n, 1)).toFixed(4)}`);
}
