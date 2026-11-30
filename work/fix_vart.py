from pathlib import Path

p = Path("web/pbr_kernels.c")
s = p.read_text(encoding="utf-8")
s = s.replace("float sd = vart > 0.0f ? sqrtf_js(vart) : 0.0f;",
              "float sd = varr > 0.0f ? sqrtf_js(varr) : 0.0f;")
p.write_text(s, encoding="utf-8")
print("typo fixed")
