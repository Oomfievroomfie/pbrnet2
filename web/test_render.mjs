// Exercise the page's own render()/fillDownloads() against DOM stubs, so the packed view is checked by
// running the shipped code rather than by re-implementing its arithmetic here.
import { readFileSync } from "node:fs";

const html = readFileSync(new URL("./pbr_infer_r33_stat9hint2.html", import.meta.url), "utf-8");
const script = html.slice(html.indexOf("(function setEngine()"), html.lastIndexOf("</script>"));

function grab(name) {
  const start = script.indexOf("function " + name + "(");
  if (start < 0) throw new Error("missing function " + name);
  let i = script.indexOf("{", start), depth = 0;
  for (; i < script.length; i++) {
    if (script[i] === "{") depth++;
    else if (script[i] === "}" && --depth === 0) break;
  }
  return script.slice(start, i + 1);
}

const els = new Map();
function fakeCanvas() {
  return {
    width: 0, height: 0, lastImage: null,
    getContext() {
      return {
        createImageData: (w, h) => ({ data: new Uint8ClampedArray(w * h * 4), width: w, height: h }),
        putImageData: (d) => { this.lastImage = d; },
      };
    },
  };
}
function el(id) {
  if (!els.has(id)) {
    if (id.startsWith("c_")) { els.set(id, fakeCanvas()); }
    else {
      // innerHTML = "" must clear the children, the way a real node does.
      const children = [];
      els.set(id, {
        value: "", textContent: "", classList: {
          s: new Set(), add(c) { this.s.add(c); }, remove(c) { this.s.delete(c); }, contains(c) { return this.s.has(c); },
        }, children, appendChild(b) { children.push(b); },
        set innerHTML(v) { if (v === "") children.length = 0; },
        get innerHTML() { return ""; },
      });
    }
  }
  return els.get(id);
}
const document = {
  createElement: (t) => t === "canvas" ? fakeCanvas() : { textContent: "", onclick: null, className: "" },
};

const src = "let lastResult = null;\n" +
  ["drawPlane", "fillDownloads", "applyFormat", "drawLatticePreview", "render"].map(grab).join("\n") +
  "\nreturn { render, fillDownloads, applyFormat, drawLatticePreview };";
const lattice = { cols: 2, rows: 2, data: new Float32Array([0.25, 0.5, 0.75, 0.25, 0.5, 0.75, 0.25, 0.5, 0.75, 0.25, 0.5, 0.75]) };
const api = new Function("$", "document", "PBR", src)(el, document, { lattice: () => lattice });

// A synthetic result: one quadrant each, so packing mistakes are visible per channel.
const n = 4, w = 2, h = 2;
const mk = (v) => { const a = new Float32Array(n); a.fill(v); return a; };
const rough = mk(0.25), ao = mk(0.5), metal = mk(0.75);
let bad = 0;
function check(label, got, want) {
  const ok = Math.abs(got - want) <= 1;
  if (!ok) { bad++; console.log(`FAIL ${label}: got ${got}, want ${want}`); }
  else console.log(`ok   ${label}: ${got}`);
}

for (const [fmt, want] of [["orm", [ao[0], rough[0], metal[0]]], ["mro", [metal[0], rough[0], ao[0]]]]) {
  el("outfmt").value = fmt;
  api.render({ w, h, roughness: rough, ao, metalness: metal });
  const img = el("c_packed").lastImage.data;
  console.log(`\n${fmt}: canvas ${el("c_packed").width}x${el("c_packed").height}`);
  check(`${fmt} R`, img[0], want[0] * 255);
  check(`${fmt} G`, img[1], want[1] * 255);
  check(`${fmt} B`, img[2], want[2] * 255);
  check(`${fmt} A`, img[3], 255);
  check(`${fmt} views.packed`, el("views").classList.contains("packed") ? 1 : 0, 1);
  console.log(`${fmt}: label "${el("l_packed").textContent}", downloads ${el("downloads").children.length} -> "${el("downloads").children.map(c => c.textContent).join(",")}"`);
  if (el("downloads").children.length !== 1) bad++;
}

el("outfmt").value = "separate";
api.render({ w, h, roughness: rough, ao, metalness: metal });
check("separate R channel", el("c_rough").lastImage.data[0], rough[0] * 255);
check("separate A channel", el("c_ao").lastImage.data[0], ao[0] * 255);
check("separate M channel", el("c_metal").lastImage.data[0], metal[0] * 255);
check("separate views.packed", el("views").classList.contains("packed") ? 1 : 0, 0);
console.log(`separate: downloads ${el("downloads").children.length} -> "${el("downloads").children.map(c => c.textContent).join(",")}"`);
if (el("downloads").children.length !== 3) bad++;

// The streaming preview must pack the same way, or the texture visibly changes at the last frame.
el("outfmt").value = "orm";
api.drawLatticePreview();
check("preview R", el("c_packed").lastImage.data[0], 0.5 * 255);
check("preview G", el("c_packed").lastImage.data[1], 0.25 * 255);
check("preview B", el("c_packed").lastImage.data[2], 0.75 * 255);
check("preview size", el("c_packed").width, 2);
el("outfmt").value = "separate";
api.drawLatticePreview();
check("preview separate G", el("c_rough").lastImage.data[0], 0.25 * 255);

// The view must follow the select with no result in hand: a browser can restore a non-default format
// on reload, and the first run's preview draws into whatever view is on screen.
api.render(null);
check("format applied with no result (packed)", el("views").classList.contains("packed") ? 1 : 0, 0);
el("outfmt").value = "orm";
api.applyFormat();
check("applyFormat orm shows packed", el("views").classList.contains("packed") ? 1 : 0, 1);
check("applyFormat orm label", /ORM packed/.test(el("l_packed").textContent) ? 1 : 0, 1);
if (el("downloads").children.length !== 1) { bad++; console.log("FAIL applyFormat downloads"); }
el("outfmt").value = "separate";
api.render(null);
check("applyFormat separate hides packed", el("views").classList.contains("packed") ? 1 : 0, 0);

console.log(bad ? `\nFAIL: ${bad} checks` : "\nPASS: packed and separate views render the right channels");
process.exit(bad ? 1 : 0);
