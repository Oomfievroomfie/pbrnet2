// Compare the WASM core against the verified JS core on the same crop.
// Both are loaded into separate global scopes; the JS core needs its own module instance.
import fs from "fs";

const [jsCorePath, wasmCorePath, weightsPath, rawPath, W, H] = process.argv.slice(2);
const w = parseInt(W, 10), h = parseInt(H, 10);
const weightsText = fs.readFileSync(weightsPath, "utf8");
const rgba = new Uint8Array(fs.readFileSync(rawPath));
const wasmBytes = new Uint8Array(fs.readFileSync(weightsPath.replace(/\.json$/, ".wasm")));

function run(corePath, useWasm) {
  globalThis.PBR_WEIGHTS = JSON.parse(weightsText);
  globalThis.PBR_WASM = useWasm ? wasmBytes : undefined;
  globalThis.PBR_USE_WASM = useWasm;
  delete globalThis.PBR;
  new Function(fs.readFileSync(corePath, "utf8"))();
  const info = globalThis.PBR.init();
  const res = globalThis.PBR.infer(rgba, w, h, { mode: "circular", hint: 0.5, rate: 1 });
  return { res, info };
}

const js = run(jsCorePath, true);     // JS feature builder + wasm matmul (verified)
const wk = run(wasmCorePath, true);   // all-WASM kernels
console.log("js core engine:", js.info.wasm, " wasm core engine:", wk.info.wasm, wk.info.meta ? "" : "");

for (const ch of ["roughness", "ao", "metalness"]) {
  let maxd = 0, sum = 0, at = -1;
  for (let i = 0; i < js.res[ch].length; i++) {
    const d = Math.abs(js.res[ch][i] - wk.res[ch][i]);
    if (d > maxd) { maxd = d; at = i; }
    sum += d;
  }
  console.log(`${ch.padEnd(10)} max|diff| ${maxd.toFixed(6)} mean ${(sum / js.res[ch].length).toFixed(6)}` +
    ` at ${at} (js ${js.res[ch][at].toFixed(4)} wasm ${wk.res[ch][at].toFixed(4)})`);
}
console.log("js metalness mean  ", (js.res.metalness.reduce((a, b) => a + b, 0) / js.res.metalness.length).toFixed(4));
console.log("wasm metalness mean", (wk.res.metalness.reduce((a, b) => a + b, 0) / wk.res.metalness.length).toFixed(4));
