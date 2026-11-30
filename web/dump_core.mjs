// Dump the core's intermediates for one pixel, for comparison with PyTorch.
import fs from "fs";

const [corePath, weightsPath, rawPath, W, H, px, py, outPath] = process.argv.slice(2);
globalThis.PBR_WEIGHTS = JSON.parse(fs.readFileSync(weightsPath, "utf8"));
const wasmPath = weightsPath.replace(/\.json$/, ".wasm");
if (fs.existsSync(wasmPath)) globalThis.PBR_WASM = new Uint8Array(fs.readFileSync(wasmPath));
new Function(fs.readFileSync(corePath, "utf8"))();

const d = globalThis.PBR.debug(new Uint8Array(fs.readFileSync(rawPath)),
  parseInt(W, 10), parseInt(H, 10), { mode: "circular", hint: 0.5 },
  parseInt(px, 10), parseInt(py, 10));
fs.writeFileSync(outPath, JSON.stringify(d));
console.log("g[:6]   ", d.g.slice(0, 6).map(v => v.toFixed(4)).join(" "));
console.log("s9      ", d.s9.map(v => v.toFixed(4)).join(" "));
console.log("gate    ", d.gate.toFixed(4));
console.log("desc[:6]", d.desc.slice(0, 6).map(v => v.toFixed(4)).join(" "));
console.log("chroma  ", d.chroma.slice(0, 6).map(v => v.toFixed(4)).join(" "));
console.log("local   ", d.local.slice(0, 6).map(v => v.toFixed(4)).join(" "));
console.log("logits  ", d.logits.map(v => v.toFixed(4)).join(" "));
