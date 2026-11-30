// Per-pixel cost on a larger image, with setup and inference separated.
import fs from "fs";

const [corePath, weightsPath, rawPath, W, H] = process.argv.slice(2);
const w = parseInt(W, 10), h = parseInt(H, 10);
globalThis.PBR_WEIGHTS = JSON.parse(fs.readFileSync(weightsPath, "utf8"));
const wasmPath = weightsPath.replace(/\.json$/, ".wasm");
if (fs.existsSync(wasmPath)) globalThis.PBR_WASM = new Uint8Array(fs.readFileSync(wasmPath));
new Function(fs.readFileSync(corePath, "utf8"))();
const rgba = new Uint8Array(fs.readFileSync(rawPath));
globalThis.PBR.init();

for (const rate of [1, 2]) {
  const t0 = Date.now();
  const plan = globalThis.PBR.prepare(rgba, w, h, { mode: "circular", hint: 0.5, rate });
  const tPrep = Date.now() - t0;
  let steps = 0;
  const t1 = Date.now();
  let res;
  do { res = globalThis.PBR.step(32); steps++; } while (!res.done);
  const tInfer = Date.now() - t1;
  const t2 = Date.now();
  globalThis.PBR.result();
  const tResult = Date.now() - t2;
  const npx = w * h;
  console.log(`rate ${rate}: ${npx} px  setup ${tPrep} ms  infer ${tInfer} ms ` +
    `(${(tInfer * 1000 / npx).toFixed(2)} us/px)  blend ${tResult} ms  ` +
    `total ${tPrep + tInfer + tResult} ms`);
}
