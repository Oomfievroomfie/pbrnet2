// The pooled path must produce exactly the same lattice as the single-threaded one: workers own bands
// of rows and nothing else is shared, so the comparison is bit-identical or the split is wrong.
import fs from "node:fs";
import { install } from "./worker_shim.mjs";

const [weightsPath, rawPath, W, H, threadsArg] = process.argv.slice(2);
const w = parseInt(W, 10), h = parseInt(H, 10);
const THREADS = parseInt(threadsArg || "4", 10);

const PBR = install(weightsPath, THREADS);
const rgba = new Uint8Array(fs.readFileSync(rawPath));
const opts = { mode: "circular", hint: 0.5, rate: 1 };

function equal(a, b) {
  if (a.length !== b.length) return { same: false, why: `length ${a.length} vs ${b.length}` };
  let diff = 0, worst = 0, first = -1;
  for (let i = 0; i < a.length; i++) {
    if (a[i] !== b[i]) {
      diff++;
      const d = Math.abs(a[i] - b[i]);
      if (d > worst) worst = d;
      if (first < 0) first = i;
    }
  }
  return { same: diff === 0, diff, worst, first };
}

const t1 = Date.now();
const info1 = PBR.prepare(rgba, w, h, opts);
while (!PBR.step(1 << 20).done) { /* run to completion */ }
const single = PBR.lattice().data.slice();
const tSingle = Date.now() - t1;

const r1 = PBR.infer(rgba, w, h, opts);

const started = await PBR.startThreads(THREADS);
if (started !== THREADS) {
  console.log(`FAIL: only ${started} of ${THREADS} workers started`);
  process.exit(1);
}
const t2 = Date.now();
const info2 = await PBR.prepareThreaded(rgba, w, h, opts);
while (!(await PBR.stepThreaded(1 << 20)).done) { /* run to completion */ }
const pooled = PBR.lattice().data.slice();
const tPool = Date.now() - t2;

// the same result must come back through result() as well, blending included
const r2 = PBR.result();
const blended = ["roughness", "ao", "metalness"].map(ch => equal(r1[ch], r2[ch]));

console.log(`lattice ${info1.cols} x ${info1.rows}  gate ${info1.gate.toFixed(6)} vs ${info2.gate.toFixed(6)}`);
console.log(`single thread ${tSingle} ms   ${started} workers ${tPool} ms`);
const stats = equal(info1.stats, info2.stats);
console.log(`statistics head: ${stats.same ? "identical" : "DIFFERENT"}`);
const cmp = equal(single, pooled);
console.log(cmp.same
  ? `lattice: identical (${single.length} values)`
  : `lattice: FAIL, ${cmp.diff} of ${single.length} values differ, worst ${cmp.worst}, first at ${cmp.first}`);
for (let i = 0; i < 3; i++) {
  console.log(`blended ${["roughness", "ao", "metalness"][i]}: ` +
    (blended[i].same ? "identical" : `FAIL (${blended[i].diff} values)`));
}
const ok = cmp.same && stats.same && blended.every(b => b.same);
console.log(ok ? "PASS: the pooled path is bit-identical to the single-threaded path"
               : "FAIL: pooled and single-threaded paths disagree");
PBR.stopThreads();
process.exit(ok ? 0 : 1);
