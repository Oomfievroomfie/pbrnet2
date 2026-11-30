from pathlib import Path

# 1. add reset_all to the kernels and rebuild
p = Path("web/pbr_kernels.c")
s = p.read_text(encoding="utf-8")
s = s.replace("EXPORT void reset(void) { g_top = g_mark; }",
              "EXPORT void reset(void) { g_top = g_mark; }\n"
              "EXPORT void reset_all(void) { g_top = 0; }")

p.write_text(s, encoding="utf-8")
print("reset_all added")

# 2. use the new kernels module in the generator
p = Path("work/gen_web.py")
s = p.read_text(encoding="utf-8")
s = s.replace('ap.add_argument("--wasm", default="web/matmul.wasm")',
              'ap.add_argument("--wasm", default="web/pbr_kernels.wasm")')
p.write_text(s, encoding="utf-8")
print("generator embeds pbr_kernels.wasm")

# 3. core.js: base-reset each prepare, drop the mark() call
p = Path("web/core.js.new")
s = p.read_text(encoding="utf-8")
s = s.replace("  function upload(nw) {\n    M.mark();\n", "  function upload(nw) {\n")
s = s.replace("    M.reset();\n    const pImg = M.alloc(w * h * 4);",
              "    M.reset_all();\n    const pImg = M.alloc(w * h * 4);")
p.write_text(s, encoding="utf-8")
print("core.js.new uses reset_all")
