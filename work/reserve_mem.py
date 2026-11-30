from pathlib import Path

p = Path("web/core.js")
s = p.read_text(encoding="utf-8")

old = """  function ensure(bytes) {
    const need = Math.ceil((M.alloc(0) - (MEM.buffer.byteLength - bytes)) / 65536);
    if (bytes > MEM.buffer.byteLength) M.memory.grow(Math.ceil((bytes + 65536) / 65536));
  }"""
assert s.count(old) == 1
new = """  // The C allocator never grows memory; JS reserves enough for one image up front.
  function reserve(bytes) {
    const have = MEM.buffer.byteLength;
    if (bytes > have) MEM.grow(Math.ceil((bytes - have) / 65536) + 1);
  }"""
s = s.replace(old, new)

old = """    M.reset_all();
    const pImg = M.alloc(w * h * 4);"""
assert s.count(old) == 1
new = """    // extended image plus one full-size upsample at each pyramid step, with margin
    const extBytes = 3 * (w + 2 * EXT) * (h + 2 * EXT) * 4;
    reserve(6 * extBytes + 64 * 1024 + nw * (META.in_trunk + 512) * 4);
    M.reset_all();
    const pImg = M.alloc(w * h * 4);"""
s = s.replace(old, new)
p.write_text(s, encoding="utf-8")
print("memory reservation added")
