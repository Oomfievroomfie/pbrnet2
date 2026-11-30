from pathlib import Path

p = Path("work/cmp_js.py")
lines = p.read_text(encoding="utf-8").splitlines()
out = []
for line in lines:
    if "js pyramid dims" in line:
        break
    out.append(line)
p.write_text("\n".join(out) + "\n", encoding="utf-8")
print("cmp_js.py trimmed to the stage comparison")
