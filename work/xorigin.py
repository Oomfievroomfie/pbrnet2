from pathlib import Path

p = Path("web/pbr_kernels.c")
s = p.read_text(encoding="utf-8")

# 1. odd dimensions: the padded length is n + (n&1) + 2, so the output length is that over two
old = """    Buf o;
    o.w = a.w / 2 + 1;
    o.h = a.h / 2 + 1;"""
assert s.count(old) == 1
s = s.replace(old, """    Buf o;
    o.w = (a.w + (a.w & 1) + 2) / 2;
    o.h = (a.h + (a.h & 1) + 2) / 2;""")

# 2. x origin for row_features, so a single lattice point can be sampled (and tiling is possible)
old = "EXPORT void row_features(int y, int nw, int rate, float hint, int desc_cw, int out_ptr) {"
assert s.count(old) == 1
s = s.replace(old, "EXPORT void row_features(int y, int x0, int nw, int rate, float hint, int desc_cw, int out_ptr) {")
old = "        const int x = i * rate;"
assert s.count(old) == 1
s = s.replace(old, "        const int x = x0 + i * rate;")
p.write_text(s, encoding="utf-8")
print("kernels: odd sizes + x origin")

p = Path("web/core.js")
s = p.read_text(encoding="utf-8")
s = s.replace("M.row_features(j * S.rate, S.nw, S.rate, S.hint, dims[0], P.feat);",
              "M.row_features(j * S.rate, 0, S.nw, S.rate, S.hint, dims[0], P.feat);")
s = s.replace("M.row_features(py, 1, rate, S.hint, P.dims[0], P.feat);",
              "M.row_features(py, px, 1, 1, S.hint, P.dims[0], P.feat);")
p.write_text(s, encoding="utf-8")
print("core.js: pass the x origin")
