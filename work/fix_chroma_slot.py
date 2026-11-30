"""Fix the chroma centre-index bug in core.js and the mirror, and drop the abandoned C kernel."""
from pathlib import Path

W = Path(__file__).parent

p = W.parent / "web" / "core.js"
s = p.read_text(encoding="utf-8")
old = """        if (i === ZERO[k]) {"""
assert s.count(old) == 1
new = """        if (LSTART[k] + i === ZERO[k]) {   // ZERO holds the index within the 223-sample list"""
s = s.replace(old, new)
p.write_text(s, encoding="utf-8")
print("core.js: chroma centre index fixed")

p = W / "mirror.py"
s = p.read_text(encoding="utf-8")
assert s.count("if i == ZERO[k]:") == 1
s = s.replace("if i == ZERO[k]:", "if LSTART[k] + i == ZERO[k]:")
p.write_text(s, encoding="utf-8")
print("mirror.py: same fix")

dead = W.parent / "web" / "kernels.c"
if dead.exists():
    dead.unlink()
    print("removed the abandoned web/kernels.c (superseded by the hand-written wasm)")
