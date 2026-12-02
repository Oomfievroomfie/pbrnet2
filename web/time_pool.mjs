// Time the page's real worker pool on a 1024x1024 texture, split into phases, at several worker counts.
// Uses the same core.js + worker.js and the same message protocol as the page; only Blob/URL worker
// creation is shimmed (see worker_shim.mjs).
import fs from "node:fs";
import { install } from "./worker_shim.mjs";

const page = process.argv[2] || "web/_test/weights_th8_ship.json";
const rgbaFile = process.argv[3] || "web/_test/crop_1024.rgba";
const N = process.argv.slice(4).map(Number).filter((x) => x > 0);
const sizes = N.length ? N : [1, 2, 4, 9];

const PBR = install(page, 1024);
const rgba = new Uint8Array(fs.readFileSync(rgbaFile));
const px = (rgba.length / 4) | 0;
console.log(`texture ${px} px (${Math.sqrt(px).toFixed(0)}x${Math.sqrt(px).toFixed(0)}), weights ${page}`);

for (const n of sizes) {
  const t0 = performance.now();
  const got = await PBR.startThreads(n);
  const tInit = performance.now() - t0;

  const t1 = performance.now();
  const info = await PBR.prepareThreaded(rgba, 1024, 1024, { mode: "circular", hint: 0.5, rate: 1 });
  const tPrep = performance.now() - t1;

  const t2 = performance.now();
  let steps = 0;
  for (;;) {
    const st = await PBR.stepThreaded(64);
    steps++;
    if (st.done) break;
  }
  const tRows = performance.now() - t2;
  const t3 = performance.now();
  PBR.result();
  const tRes = performance.now() - t3;
  const total = tInit + tPrep + tRows + tRes;
  console.log(
    `${String(got).padStart(2)} workers: total ${(total / 1000).toFixed(2)} s` +
      ` | init ${(tInit / 1000).toFixed(2)} s | prepare ${(tPrep / 1000).toFixed(2)} s` +
      ` | rows ${(tRows / 1000).toFixed(2)} s | result ${(tRes / 1000).toFixed(3)} s` +
      ` | ${(px / tRows / 1e3).toFixed(1)} Mpx/s in rows, ${steps} steps, ${info.cols}x${info.rows} lattice`
  );
  PBR.stopThreads();
}
