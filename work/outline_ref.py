"""Structural outline of the reference pbr_infer.html."""
import re

s = open("../pbr_infer.html", encoding="utf-8", errors="replace").read()
lines = s.splitlines()
print("bytes", len(s), "lines", len(lines))

print("\n--- tags and top-level JS")
for i, l in enumerate(lines, 1):
    t = l.strip()
    if (t.startswith("<script") or t.startswith("</script") or t.startswith("<style")
            or t.startswith("</style") or t.startswith("<body") or t.startswith("</body")
            or re.match(r"^(async )?function \w+", t) or re.match(r"^(const|let|var) [A-Za-z_]+ =", t)
            or t.startswith("<canvas") or t.startswith("<select") or t.startswith("<button")):
        print(f"{i:6d}  {t[:120]}")

print("\n--- any base64 / typed arrays / wasm")
for pat in ("base64", "Float32Array", "WebAssembly", "wasm", "atob", "JSON.parse", "Int8Array",
            "Uint8Array", "fromCharCode"):
    print(f"  {pat:15s} {s.count(pat)}")
