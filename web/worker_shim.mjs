// node:worker_threads shim for the page's Web Workers, so the pool can be tested and timed without a
// browser. It exercises the real core.js + worker.js and the real message protocol; the only part of
// the browser path it replaces is Blob/URL worker creation.
import fs from "node:fs";
import { Worker as NodeWorker } from "node:worker_threads";
import { fileURLToPath, pathToFileURL } from "node:url";
import path from "node:path";

export const here = path.dirname(fileURLToPath(import.meta.url));

const PRELUDE = [
  "import { parentPort } from 'node:worker_threads';",
  "globalThis.self = globalThis;",
  "globalThis.postMessage = (v, t) => parentPort.postMessage(v, t);",
  "Object.defineProperty(globalThis, 'onmessage', {",
  "  configurable: true,",
  "  get() { return null; },",
  "  set(f) { parentPort.on('message', (d) => f({ data: d })); },",
  "});",
].join("\n");

// Load the page's core into this process and install a Worker that runs core.js + worker.js in a
// real worker thread.
export function install(weightsPath, size) {
  const coreSrc = fs.readFileSync(path.join(here, "core.js"), "utf8");
  const workerSrc = fs.readFileSync(path.join(here, "worker.js"), "utf8");

  const dir = path.join(here, "_test");
  fs.mkdirSync(dir, { recursive: true });
  const workerFile = path.join(dir, `worker_threads_${size}.mjs`);
  fs.writeFileSync(workerFile, PRELUDE + "\n" + coreSrc + "\n" + workerSrc);
  const workerUrl = new URL(pathToFileURL(workerFile).href);

  class ShimWorker {
    constructor() {
      this._w = new NodeWorker(workerUrl);
      this._w.on("message", (d) => { if (this.onmessage) this.onmessage({ data: d }); });
      this._w.on("messageerror", (e) => { if (this.onerror) this.onerror(e); });
      this._w.on("error", (e) => { if (this.onerror) this.onerror(e); });
    }
    postMessage(v, t) { this._w.postMessage(v, t); }
    terminate() { this._w.terminate(); }
  }
  globalThis.Worker = ShimWorker;
  globalThis.Blob = globalThis.Blob || class { constructor(a) { this.a = a; } };
  URL.createObjectURL = () => "blob:shimmed";
  URL.revokeObjectURL = () => {};

  globalThis.PBR_WEIGHTS = JSON.parse(fs.readFileSync(weightsPath, "utf8"));
  const wasmPath = weightsPath.replace(/\.json$/, ".wasm");
  if (fs.existsSync(wasmPath)) globalThis.PBR_WASM = new Uint8Array(fs.readFileSync(wasmPath));
  globalThis.PBR_CORE_SRC = coreSrc;
  globalThis.PBR_WORKER_SRC = workerSrc;
  new Function(coreSrc)();
  return globalThis.PBR;
}
