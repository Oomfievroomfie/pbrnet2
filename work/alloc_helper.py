from pathlib import Path

p = Path("web/core.js")
s = p.read_text(encoding="utf-8")

old = """  function reserve(bytes) {
    needTo(bytes);
  }"""
assert s.count(old) == 1
new = """  function reserve(bytes) {
    needTo(bytes);
  }
  // allocate n floats and make sure the memory behind them exists
  function af(n) {
    const p = M.alloc(n * 4);
    needTo(p + n * 4);
    return p;
  }
  function ai(n) {
    const p = M.alloc(n * 4);
    needTo(p + n * 4);
    return p;
  }"""
s = s.replace(old, new)

# every allocation in upload() and prepare() goes through af/ai
s = s.replace("    const pOff = M.alloc(offs.length * 4);", "    const pOff = ai(offs.length);")
s = s.replace("    const pStart = M.alloc(9 * 4);", "    const pStart = ai(9);")
s = s.replace("    const pCount = M.alloc(9 * 4);", "    const pCount = ai(9);")
s = s.replace("    const pZero = M.alloc(9 * 4);", "    const pZero = ai(9);")
s = s.replace("    const pC1 = M.alloc(L.conv1.length * 4);", "    const pC1 = af(L.conv1.length);")
s = s.replace("    const pC2 = M.alloc(L.conv2.length * 4);", "    const pC2 = af(L.conv2.length);")
s = s.replace("""      const p = M.alloc(L.bn1[k].length * 4);
      put(L.bn1[k], p);""", """      const p = af(L.bn1[k].length);
      put(L.bn1[k], p);""")
s = s.replace("""      const p = M.alloc(L.bn2[k].length * 4);
      put(L.bn2[k], p);""", """      const p = af(L.bn2[k].length);
      put(L.bn2[k], p);""")
s = s.replace("""      const pw = M.alloc(l.w.length * 4);
      put(l.w, pw);
      const pb = M.alloc(l.b.length * 4);
      put(l.b, pb);""", """      const pw = af(l.w.length);
      put(l.w, pw);
      const pb = af(l.b.length);
      put(l.b, pb);""")
s = s.replace("    const pow = M.alloc(L.out.w.length * 4);", "    const pow = af(L.out.w.length);")
s = s.replace("    const pob = M.alloc(L.out.b.length * 4);", "    const pob = af(L.out.b.length);")
s = s.replace("""    const feat = M.alloc(nw * dims[0] * 4);
    const bufs = [M.alloc(nw * Math.max(...dims) * 4), M.alloc(nw * Math.max(...dims) * 4)];
    const out3 = M.alloc(nw * 3 * 4);
    const g54 = M.alloc(54 * 4);""", """    const feat = af(nw * dims[0]);
    const bufs = [af(nw * Math.max(...dims)), af(nw * Math.max(...dims))];
    const out3 = af(nw * 3);
    const g54 = af(54);""")
s = s.replace("    const pImg = M.alloc(w * h * 4);", "    const pImg = af(w * h);")
s = s.replace("    needTo(pImg + w * h * 4);\n    new Uint8Array", "    new Uint8Array")
p.write_text(s, encoding="utf-8")
print("allocations now reserve memory")
