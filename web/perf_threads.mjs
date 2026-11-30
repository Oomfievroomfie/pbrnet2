// Per-pixel cost of the pooled path, for comparison with web/perf2.mjs (single thread).
import fs from "node:fs";
import { install } from "./worker_shim.mjs";

const [weightsPath, rawPath, W, H, threadsArg] = process.argv.slice(2);
const w = parseInt(W, 10), h = parseInt(H, 10);
const THREADS = parseInt(threadsArg || "4", 10);

const PBR = install(weightsPath, THREADS);
const rgba = new Uint8Array(fs.readFileSync(rawPath));
const npx = w * h;

const started = await PBR.startThreads(THREADS);
const t0 = Date.now();
const info = await PBR.prepareThreaded(rgba, w, h, { mode: "circular", hint: 0.5, rate: 1 });
const tPrep = Date.now() - t0;
const t1 = Date.now();
while (!(await PBR.stepThreaded(2)).done) { /* run to completion */ }
const tInfer = Date.now() - t1;
const t2 = Date.now();
PBR.result();
const tResult = Date.now() - t2;
console.log(`${started} workers, ${w} x ${h}: setup ${tPrep} ms  infer ${tInfer} ms ` +
  `(${(tInfer * 1000 / npx).toFixed(1)} us/px)  blend ${tResult} ms  ` +
  `total ${tPrep + tInfer + tResult} ms  rss ${(process.memoryUsage().rss / 1e6).toFixed(0)} MB`);
PBR.stopThreads();
