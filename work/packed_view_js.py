from pathlib import Path

p = Path("web/template.html")
s = p.read_text(encoding="utf-8")

old_preview = """function drawLatticePreview() {
  const L = PBR.lattice();
  if (!L) return;
  for (const [id, ch] of [["c_rough", 0], ["c_ao", 1], ["c_metal", 2]]) {"""
assert s.count(old_preview) == 1
new_preview = """function drawLatticePreview() {
  const L = PBR.lattice();
  if (!L) return;
  const fmt = $("outfmt").value;
  if (fmt !== "separate") {
    // Same packing as the finished map, so the streaming preview shows the texture that will be saved.
    const c = $("c_packed");
    c.width = L.cols; c.height = L.rows;
    const ctx = c.getContext("2d");
    const img = ctx.createImageData(L.cols, L.rows);
    for (let i = 0, p = 0; i < L.cols * L.rows; i++, p += 4) {
      const r = L.data[i * 3], a = L.data[i * 3 + 1], m = L.data[i * 3 + 2];
      img.data[p] = Math.round(Math.max(0, Math.min(1, fmt === "orm" ? a : m)) * 255);
      img.data[p + 1] = Math.round(Math.max(0, Math.min(1, r)) * 255);
      img.data[p + 2] = Math.round(Math.max(0, Math.min(1, fmt === "orm" ? m : a)) * 255);
      img.data[p + 3] = 255;
    }
    ctx.putImageData(img, 0, 0);
    return;
  }
  for (const [id, ch] of [["c_rough", 0], ["c_ao", 1], ["c_metal", 2]]) {"""
s = s.replace(old_preview, new_preview)

old = """function finish(cancelled) {
  cancelAnimationFrame(rafId);
  $("run").disabled = false;
  $("cancel").disabled = true;
  const res = PBR.result();
  drawPlane("c_rough", res.roughness, res.w, res.h, true);
  drawPlane("c_ao", res.ao, res.w, res.h, true);
  drawPlane("c_metal", res.metalness, res.w, res.h, true);
  const fmt = $("outfmt").value;
  const box = $("downloads");
  box.innerHTML = "";
  if (fmt === "separate") {
    for (const [id, name] of [["c_rough", "roughness"], ["c_ao", "ao"], ["c_metal", "metalness"]]) {
      const b = document.createElement("button");
      b.className = "ghost";
      b.textContent = name + ".png";
      b.onclick = () => download($(id), "__TAG___" + name + ".png");
      box.appendChild(b);
    }
  } else {
    const c = document.createElement("canvas");
    c.width = res.w; c.height = res.h;
    const ctx = c.getContext("2d");
    const d = ctx.createImageData(res.w, res.h);
    for (let i = 0, p = 0; i < res.w * res.h; i++, p += 4) {
      const red = fmt === "orm" ? res.ao[i] : res.metalness[i];
      const blue = fmt === "orm" ? res.metalness[i] : res.ao[i];
      d.data[p] = red * 255;
      d.data[p + 1] = res.roughness[i] * 255;
      d.data[p + 2] = blue * 255;
      d.data[p + 3] = 255;
    }
    ctx.putImageData(d, 0, 0);
    const b = document.createElement("button");
    b.textContent = fmt.toUpperCase() + " packed";
    b.onclick = () => download(c, "__TAG___" + fmt + ".png");
    box.appendChild(b);
  }
  $("timing").textContent =
    (cancelled ? "cancelled at " : "done in ") + (lastMs / 1000).toFixed(2) + " s \\u00b7 " +
    res.w + " \\u00d7 " + res.h + " \\u00b7 every " + res.rate + " px";
}"""
assert s.count(old) == 1, s.count(old)
new = """let lastResult = null;

// Fill #downloads with one button per file the current format produces.
function fillDownloads() {
  const fmt = $("outfmt").value;
  const box = $("downloads");
  box.innerHTML = "";
  if (fmt === "separate") {
    for (const [id, name] of [["c_rough", "roughness"], ["c_ao", "ao"], ["c_metal", "metalness"]]) {
      const b = document.createElement("button");
      b.className = "ghost";
      b.textContent = name + ".png";
      b.onclick = () => download($(id), "__TAG___" + name + ".png");
      box.appendChild(b);
    }
  } else {
    const b = document.createElement("button");
    b.textContent = fmt.toUpperCase() + " packed";
    b.onclick = () => download($("c_packed"), "__TAG___" + fmt + ".png");
    box.appendChild(b);
  }
}

// Show either the three maps or the packed texture, matching #outfmt.
function render(res) {
  if (!res) return;
  const fmt = $("outfmt").value;
  if (fmt === "separate") {
    $("views").classList.remove("packed");
    drawPlane("c_rough", res.roughness, res.w, res.h, true);
    drawPlane("c_ao", res.ao, res.w, res.h, true);
    drawPlane("c_metal", res.metalness, res.w, res.h, true);
  } else {
    // ORM: R = AO, G = roughness, B = metalness.  MRO: R = metalness, G = roughness, B = AO.
    const packed = new Uint8ClampedArray(res.w * res.h * 4);
    for (let i = 0, p = 0; i < res.w * res.h; i++, p += 4) {
      packed[p] = (fmt === "orm" ? res.ao[i] : res.metalness[i]) * 255;
      packed[p + 1] = res.roughness[i] * 255;
      packed[p + 2] = (fmt === "orm" ? res.metalness[i] : res.ao[i]) * 255;
      packed[p + 3] = 255;
    }
    $("views").classList.add("packed");
    drawPlane("c_packed", packed, res.w, res.h, false);
    $("l_packed").textContent = fmt.toUpperCase() + " packed (R=" +
      (fmt === "orm" ? "AO" : "metal") + ", G=rough, B=" + (fmt === "orm" ? "metal" : "AO") + ")";
    $("i_packed").textContent = res.w + " \\u00d7 " + res.h;
  }
  fillDownloads();
}

function finish(cancelled) {
  cancelAnimationFrame(rafId);
  $("run").disabled = false;
  $("cancel").disabled = true;
  const res = PBR.result();
  lastResult = res;
  render(res);
  $("timing").textContent =
    (cancelled ? "cancelled at " : "done in ") + (lastMs / 1000).toFixed(2) + " s \\u00b7 " +
    res.w + " \\u00d7 " + res.h + " \\u00b7 every " + res.rate + " px";
}"""
s = s.replace(old, new)

old2 = """$("run").onclick = runInference;
$("cancel").onclick = () => { cancelFlag = true; };"""
assert s.count(old2) == 1
new2 = """$("run").onclick = runInference;
$("cancel").onclick = () => { cancelFlag = true; };
// Switching format redraws what is already computed; no need to run the model again.
$("outfmt").onchange = () => { if (lastResult) render(lastResult); };"""
s = s.replace(old2, new2)

p.write_text(s, encoding="utf-8")
print("template patched")
