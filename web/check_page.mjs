// Parse every inline script in the generated page, so a syntax error is caught without a browser.
import fs from "node:fs";

const html = fs.readFileSync(process.argv[2], "utf8");
const scripts = [...html.matchAll(/<script>([\s\S]*?)<\/script>/g)].map(m => m[1]);
if (!scripts.length) { console.log("FAIL: no inline script found"); process.exit(1); }
let bad = 0;
scripts.forEach((src, i) => {
  try {
    new Function(src);
    console.log(`script ${i}: parses (${(src.length / 1024).toFixed(1)} KB)`);
  } catch (e) {
    bad++;
    console.log(`script ${i}: ${e.message}`);
  }
});
// the two embedded worker sources must be non-empty strings the page can concatenate
function embedded(name) {
  const at = html.indexOf(`globalThis.${name} = "`);
  if (at < 0) return null;
  const start = html.indexOf('"', at);
  let i = start + 1;
  while (i < html.length) {
    if (html[i] === "\\") { i += 2; continue; }
    if (html[i] === '"') break;
    i++;
  }
  return JSON.parse(html.slice(start, i + 1));
}
for (const name of ["PBR_CORE_SRC", "PBR_WORKER_SRC"]) {
  const text = embedded(name);
  if (text === null) { console.log(`FAIL: ${name} not embedded`); bad++; continue; }
  const ok = text.length > 1000 && text.includes("onmessage");
  console.log(`${name}: ${ok ? "embedded" : "EMPTY"} (${(text.length / 1024).toFixed(1)} KB)`);
  if (!ok) bad++;
}
console.log(bad ? "FAIL" : "PASS: the page parses");
process.exit(bad ? 1 : 0);
