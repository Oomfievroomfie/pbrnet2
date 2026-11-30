// Run the generated page's own script in node with DOM stubs, then drive a full inference through the
// UI path: loadImage -> runInference -> rAF ticks -> finish -> render -> downloads. This is the glue a
// browser test would cover (worker pool creation, async stepping, packed output); only the actual
// drawing is faked.
import fs from "node:fs";
import { install } from "./worker_shim.mjs";

const [pagePath, weightsPath, threadsArg, prefillArg] = process.argv.slice(2);
const THREADS = threadsArg || "4";
const PREFILL = prefillArg || "";   // simulate a browser restoring the output select on reload
const html = fs.readFileSync(pagePath, "utf8");
const script = html.match(/<script>([\s\S]*?)<\/script>/)[1];

const PBR = install(weightsPath, "page");   // sets PBR_WEIGHTS/PBR_WASM/PBR_*_SRC and the Worker shim

// ---- DOM stubs ----------------------------------------------------------
const W = 64, H = 64;
const albedo = new Uint8ClampedArray(W * H * 4);
for (let y = 0; y < H; y++) {
  for (let x = 0; x < W; x++) {
    const p = (y * W + x) * 4;
    albedo[p] = (x * 4) & 255; albedo[p + 1] = (y * 4) & 255; albedo[p + 2] = 128; albedo[p + 3] = 255;
  }
}

function ctx2d(canvas) {
  return {
    drawImage() {},
    getImageData: () => ({ data: albedo, width: W, height: H }),
    createImageData: (w, h) => ({ data: new Uint8ClampedArray(w * h * 4), width: w, height: h }),
    putImageData(d) { canvas._img = d; },
    set fillStyle(v) {}, fillRect() {},
  };
}
function canvasEl() {
  const c = { width: 0, height: 0, _img: null };
  c.getContext = (t) => (t === "2d" ? ctx2d(c) : null);
  c.toDataURL = () => "data:image/png;base64,stub";
  return c;
}

const els = new Map();
function el(id) {
  if (!els.has(id)) {
    if (id.startsWith("c_")) { els.set(id, canvasEl()); }
    else {
      const children = [];
      els.set(id, {
        id, value: id === "threads" ? "1" : (id === "hint" ? "0.5" : (id === "rate" ? "1" : (id === "outfmt" ? "separate" : (id === "mode" ? "circular" : "")))),
        textContent: "", checked: false, disabled: false, title: "",
        style: {}, classList: {
          s: new Set(), add(c) { this.s.add(c); }, remove(c) { this.s.delete(c); }, contains(c) { return this.s.has(c); },
        },
        children, appendChild(b) { children.push(b); return b; },
        set innerHTML(v) { if (v === "") children.length = 0; },
        get innerHTML() { return ""; },
        click() {},
      });
    }
  }
  return els.get(id);
}

class FakeImage {
  set src(v) { this.naturalWidth = W; this.naturalHeight = H; setTimeout(() => this.onload && this.onload(), 0); }
}
const document = {
  getElementById: el,
  createElement: (t) => (t === "canvas" ? canvasEl() : { textContent: "", onclick: null, className: "", click() {} }),
};
const rafQueue = [];
let rafId = 1;
const realSetTimeout = setTimeout;
globalThis.document = document;
globalThis.Image = FakeImage;
Object.defineProperty(globalThis, "navigator", { value: { hardwareConcurrency: 12 }, configurable: true });
globalThis.requestAnimationFrame = (f) => { rafQueue.push(f); return rafId++; };
globalThis.cancelAnimationFrame = () => {};
const tick = () => {
  const q = rafQueue.splice(0, rafQueue.length);
  for (const f of q) f(performance.now());
  realSetTimeout(tick, 0);
};

const run = new Function(script + "\n;return { runInference, loadImage, render, $ };\n");
// Browser-prefilled form state exists before the page's script runs, so set it first.
if (PREFILL) el("outfmt").value = PREFILL;
const page = run();
console.log("engine:", PBR.init().wasm ? "wasm" : "none");
tick();

// The views must already match the select before anything has been predicted.
const packedBefore = page.$("views").classList.contains("packed");
console.log("views.packed before any run:", packedBefore, "(format", JSON.stringify(page.$("outfmt").value) + ")");

await page.loadImage({});
const defaultThreads = page.$("threads").value;
console.log("default thread count:", defaultThreads,
  "options:", page.$("threads").children.map((o) => o.value).join(","));
page.$("threads").value = THREADS;
const FMT = PREFILL || "orm";
const packedMode = FMT !== "separate";
page.$("outfmt").value = FMT;
page.runInference();

const started = Date.now();
let sawPreview = false;
while (page.$("run").disabled) {
  if (packedMode && page.$("c_packed")._img !== null) sawPreview = true;   // drawn mid-run
  if (Date.now() - started > 120000) { console.log("FAIL: inference did not finish"); process.exit(1); }
  await new Promise((r) => realSetTimeout(r, 5));
}
const timing = page.$("timing").textContent;
const stats = page.$("stats").textContent;
const downloads = page.$("downloads").children.map((c) => c.textContent);
const packed = page.$("c_packed");
console.log("timing:  ", timing);
console.log("stats:  ", stats);
console.log("downloads:", downloads.join(", "));
console.log("packed canvas:", packed.width + "x" + packed.height,
  "class packed:", page.$("views").classList.contains("packed"));

let bad = 0;
const want = [
  [page.$("run").disabled === false, "run button re-enabled"],
  [/^done in/.test(timing), `timing says done ("${timing}")`],
  [packedMode
    ? downloads.length === 1 && new RegExp(FMT.toUpperCase()).test(downloads[0])
    : downloads.length === 3 && /roughness/.test(downloads[0]),
    `${packedMode ? "one packed" : "three map"} download(s): ${downloads.join(",")}`],
  [page.$("views").classList.contains("packed") === packedMode,
    `packed view ${packedMode ? "showing" : "hidden"}`],
  [packedMode ? packed.width === W && packed._img !== null : true,
    "the packed canvas was drawn at the image size"],
  [packedMode ? sawPreview : true, "the packed canvas was previewed during the run, not only at the end"],
  [page.$("c_rough")._img !== null || packedMode, "the channel canvases were drawn"],
  [packedBefore === packedMode, `views matched the format before the first run`],
  [parseInt(THREADS, 10) <= 1 || new RegExp(`\\b${THREADS} workers\\b`).test(stats),
    `stats report ${THREADS} workers ("${stats.slice(-30)}")`],
  [defaultThreads === "4", `the default thread count is 4 ("${defaultThreads}")`],
  [/predicted material statistics/.test(stats), "statistics line present"],
];
for (const [ok, what] of want) {
  if (!ok) { bad++; console.log("FAIL:", what); } else { console.log("ok  :", what); }
}

// A second run reuses the pool (same worker count) and must finish just as cleanly.
page.runInference();
const again = Date.now();
while (page.$("run").disabled) {
  if (Date.now() - again > 120000) { console.log("FAIL: the second run did not finish"); process.exit(1); }
  await new Promise((r) => realSetTimeout(r, 10));
}
const second = page.$("timing").textContent;
console.log("second run:", second);
if (!/^done in/.test(second)) { bad++; console.log("FAIL: second run did not report done"); }
else console.log("ok  : second run finished (pool reused)");

PBR.stopThreads();
console.log(bad ? `FAIL: ${bad} checks` : "PASS: the page runs an inference through its own UI code");
process.exit(bad ? 1 : 0);
