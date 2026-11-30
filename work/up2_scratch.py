from pathlib import Path

p = Path("web/pbr_kernels.c")
s = p.read_text(encoding="utf-8")

old = """// phase-0 upsample, rows then columns, truncated to (tw, th): the reference's _up2
static Buf up2(Buf a, int tw, int th) {
    Buf o;
    o.w = tw;
    o.h = th;
    o.p = alloc(3 * tw * th * 4);"""
assert s.count(old) == 1
new = """// phase-0 upsample, rows then columns, truncated to (tw, th): the reference's _up2.
// The result is consumed immediately to build the next decimation, so one scratch buffer serves every
// level - otherwise the bump allocator would keep a full-size buffer per level alive.
static int up2_scratch = 0;
static Buf up2(Buf a, int tw, int th) {
    Buf o;
    o.w = tw;
    o.h = th;
    if (!up2_scratch) up2_scratch = alloc(3 * tw * th * 4);
    o.p = up2_scratch;"""
s = s.replace(old, new)
p.write_text(s, encoding="utf-8")
print("up2 scratch added")

p = Path("web/core.js")
s = p.read_text(encoding="utf-8")
old = "    reserve(6 * extBytes + 64 * 1024 + nw * (META.in_trunk + 512) * 4);"
assert s.count(old) == 1
s = s.replace(old, "    reserve(4 * extBytes + 64 * 1024 + nw * (META.in_trunk + 512) * 4);")
p.write_text(s, encoding="utf-8")
print("reserve adjusted")
