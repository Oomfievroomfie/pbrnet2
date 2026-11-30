from pathlib import Path

p = Path("web/core.js")
s = p.read_text(encoding="utf-8")
old = "  // whole image in one call, for the test harness and for small images"
assert s.count(old) == 1
new = """  // the coarse lattice, for the page's progressive preview
  function lattice() {
    if (!S) return null;
    return { cols: S.nw, rows: S.nh, data: S.coarse, row: S.row, done: S.row >= S.nh };
  }

  // whole image in one call, for the test harness and for small images"""
s = s.replace(old, new)
s = s.replace("globalThis.PBR = { init, prepare, step, result, infer, META,",
              "globalThis.PBR = { init, prepare, step, result, lattice, infer, META,")
p.write_text(s, encoding="utf-8")
print("lattice() exposed")

# remove the old template copy
old_tpl = Path("web/template_old.html")
if old_tpl.exists():
    old_tpl.unlink()
    print("removed web/template_old.html")
