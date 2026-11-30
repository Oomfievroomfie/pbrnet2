from pathlib import Path

p = Path("web/core.js")
s = p.read_text(encoding="utf-8")

old = """  function put(arr, ptr) {
    new Float32Array(MEM.buffer, ptr, arr.length).set(arr);
  }
  function puti(arr, ptr) {
    new Int32Array(MEM.buffer, ptr, arr.length).set(arr);
  }
  // The C allocator never grows memory; JS reserves enough for one image up front.
  function reserve(bytes) {
    const have = MEM.buffer.byteLength;
    if (bytes > have) MEM.grow(Math.ceil((bytes - have) / 65536) + 1);
  }"""
assert s.count(old) == 1
new = """  // The C allocator never grows memory, so every view checks the end and grows first.
  function needTo(end) {
    const have = MEM.buffer.byteLength;
    if (end > have) MEM.grow(Math.ceil((end - have) / 65536) + 1);
  }
  function put(arr, ptr) {
    needTo(ptr + arr.length * 4);
    new Float32Array(MEM.buffer, ptr, arr.length).set(arr);
  }
  function puti(arr, ptr) {
    needTo(ptr + arr.length * 4);
    new Int32Array(MEM.buffer, ptr, arr.length).set(arr);
  }
  function f32view(ptr, n) {
    needTo(ptr + n * 4);
    return new Float32Array(MEM.buffer, ptr, n);
  }
  function reserve(bytes) {
    needTo(bytes);
  }"""
s = s.replace(old, new)

# the two places that build views for reading back must use f32view
s = s.replace("    g.set(new Float32Array(MEM.buffer, P.g54, 54).slice());",
              "    g.set(f32view(P.g54, 54).slice());")
s = s.replace("      const view = new Float32Array(MEM.buffer, P.out3, S.nw * 3);",
              "      const view = f32view(P.out3, S.nw * 3);")
s = s.replace("    new Uint8Array(MEM.buffer, pImg, w * h * 4).set(rgba);",
              "    needTo(pImg + w * h * 4);\n    new Uint8Array(MEM.buffer, pImg, w * h * 4).set(rgba);")
p.write_text(s, encoding="utf-8")
print("on-demand growth for every view")
