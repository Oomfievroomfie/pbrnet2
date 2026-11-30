from pathlib import Path

p = Path("work/cmp_js.py")
s = p.read_text(encoding="utf-8")
old = 'cmp("logits", js["logits"], ref_logits)'
assert s.count(old) == 1
add = old + '''
print("  js pyramid dims", js["ds0dims"], js["ds1dims"], "ext", js["extdims"])
print("  js ds0[:8]", [round(v, 6) for v in js["ds0"]])
print("  js ds1[:8]", [round(v, 6) for v in js["ds1"]])
levels = [ext_img]
cur = ext_img
for k in range(1, 9):
    dk = down2(cur, "circular")
    levels.append(dk)
    if k < 8:
        cur = up2(dk, ext_img.shape[2], ext_img.shape[1])
print("  py ds0 dims", levels[1].shape[1:], " ds0[:8]", [round(v, 6) for v in levels[1][0].reshape(-1)[:8]])
print("  py ds1 dims", levels[2].shape[1:], " ds1[:8]", [round(v, 6) for v in levels[2][0].reshape(-1)[:8]])'''
p.write_text(s.replace(old, add), encoding="utf-8")
print("cmp_js.py updated")
