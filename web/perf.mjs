// Where the time goes: rate (fewer pixels) vs WASM on/off.
import fs from "fs";

const [corePath, weightsPath, rawPath, W, H] = process.argv.slice(2);
const w = parseInt(W, 10), h = parseInt(H, 10);
globalThis.PBR_WEIGHTS = JSON.parse(fs.readFileSync(weightsPath, "utf8"));
const wasmPath = weightsPath.replace(/\.json$/, ".wasm");
globalThis.PBR_WASM = new Uint8Array(fs.readFileSync(wasmPath));
new Function(fs.readFileSync(corePath, "utf8"))();
const rgba = new Uint8Array(fs.readFileSync(rawPath));
globalThis.PBR.init();
for (const [rate, useWasm] of [[1, false], [1, true], [2, true], [4, true]]) {
  globalThis.PBR_USE_WASM = useWasm;
  const t0 = Date.now();
  globalThis.PBR.infer(rgba, w, h, { mode: "circular", hint: 0.5, rate });
  const ms = Date.now() - t0;
  const px = Math.ceil(w / rate) * Math.ceil(h / rate);
  console.log(`rate ${rate} wasm ${useWasm}: ${ms} ms  (${(ms * 1000 / px).toFixed(1)} us/px)`);
}
