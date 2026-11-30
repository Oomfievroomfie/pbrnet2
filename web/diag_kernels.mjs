// Diagnose: compare the extended-image value and the first descriptor sample, both sides.
import fs from "fs";

const [weightsPath, wasmPath, rawPath, W, H] = process.argv.slice(2);
const w = parseInt(W, 10), h = parseInt(H, 10);
const WJ = JSON.parse(fs.readFileSync(weightsPath, "utf8"));
const META = WJ.meta, EXT = META.ext;
function b64f32(b) {
  const bin = atob(b); const u = new Uint8Array(bin.length);
  for (let i = 0; i < bin.length; i++) u[i] = bin.charCodeAt(i);
  return new Float32Array(u.buffer);
}
const inst = new WebAssembly.Instance(new WebAssembly.Module(new Uint8Array(fs.readFileSync(wasmPath))), {});
const M = inst.exports, MEM = M.memory;
function af(n) { return M.alloc(n * 4); }
function getF(p, n) { return Array.from(new Float32Array(MEM.buffer, p, n)); }
const rgba = new Uint8Array(fs.readFileSync(rawPath));

M.reset_all();
const pImg = af(w * h);
new Uint8Array(MEM.buffer, pImg, w * h * 4).set(rgba);
M.set_image(pImg, w, h, 0, EXT);
M.build_pyramid();

const PX = 40, PY = 30;
const so = (PY * w + PX) * 4;
console.log("rgba at pixel:", rgba[so], rgba[so + 1], rgba[so + 2]);
const out = af(3);
M.fetch(0, PY + EXT, PX + EXT, out);
console.log("C  ext level0 at (PY+EXT, PX+EXT):", getF(out, 3).map(v => v.toFixed(4)).join(" "));
console.log("C  ext dims:", M.ext_w(), "x", M.ext_h());
for (let k = 0; k < 3; k++) {
  M.fetch(k, PY + EXT, PX + EXT, out);
  console.log(`C  level ${k} centre:`, getF(out, 3).map(v => v.toFixed(4)).join(" "));
}
