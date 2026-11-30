from pathlib import Path

p = Path("web/build_kernels.ps1")
s = p.read_text(encoding="utf-8")
old = "'-Wl,--export=alloc', '-Wl,--export=mark', '-Wl,--export=reset',"
assert s.count(old) == 1
s = s.replace(old, "  '-Wl,--export=alloc', '-Wl,--export=mark', '-Wl,--export=reset', '-Wl,--export=reset_all',")
p.write_text(s, encoding="utf-8")
print("reset_all exported")
