// Compare the generated JS pipeline against PyTorch on the same image, both modes, three hints.
//
//   node web/test_web.mjs <core.js> <weights.json> <input.rgba> <w> <h> <expected.npz-as-json>
//
// The expected values come from verify_gen.py, which runs the trained model at hint 0.5/0/1 and
// writes the three maps. This is the check that the browser code computes what the model computes.
import fs from "fs";

const corePath = process.argv[2];
const weightsPath = process.argv[3];
const rawPath = process.argv[4];
const W = parseInt(process.argv[5], 10);
const H = parseInt(process.argv[6], 10);
const expectedPath = process.argv[7];

const weights = JSON.parse(fs.readFileSync(weightsPath, "utf8"));
globalThis.PBR_WEIGHTS = weights;
const wasmPath = weightsPath.replace(/\.json$/, ".wasm");
if (fs.existsSync(wasmPath)) {
  globalThis.PBR_WASM = new Uint8Array(fs.readFileSync(wasmPath));
}
new Function(fs.readFileSync(corePath, "utf8"))();

const info = globalThis.PBR.init();
console.log("engine:", info.wasm ? "wasm" : "js", "| model:", info.meta.tag);

const rgba = new Uint8Array(fs.readFileSync(rawPath));
if (rgba.length !== W * H * 4) {
  console.error(`raw is ${rgba.length} bytes, expected ${W * H * 4}`);
  process.exit(1);
}
const expected = JSON.parse(fs.readFileSync(expectedPath, "utf8"));

let worst = 0;
for (const key of Object.keys(expected)) {
  const { mode, hint } = expected[key];
  globalThis.PBR_USE_WASM = true;
  const t0 = Date.now();
  const res = globalThis.PBR.infer(rgba, W, H, { mode, hint, rate: 1 });
  const ms = Date.now() - t0;
  const got = {
    roughness: Array.from(res.roughness),
    ao: Array.from(res.ao),
    metalness: Array.from(res.metalness),
  };
  let maxd = 0, sum = 0;
  for (const ch of ["roughness", "ao", "metalness"]) {
    const ref = expected[key][ch];
    for (let i = 0; i < ref.length; i++) {
      const d = Math.abs(got[ch][i] - ref[i]);
      if (d > maxd) maxd = d;
      sum += d;
    }
  }
  worst = Math.max(worst, maxd);
  console.log(`${key.padEnd(18)} mode=${mode.padEnd(9)} hint=${hint}  ` +
    `max |diff| ${maxd.toFixed(6)}  mean |diff| ${(sum / (3 * W * H)).toFixed(6)}  ` +
    `time ${ms} ms  gate ${res.gate.toFixed(4)}`);
}
console.log(worst < 2e-3 ? "PASS: JS matches PyTorch"
                         : "FAIL: divergence " + worst.toFixed(6));
process.exit(worst < 2e-3 ? 0 : 1);
