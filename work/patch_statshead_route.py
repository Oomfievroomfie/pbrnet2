"""Route every descriptor build that must feed a stats head through EV.with_stats_head."""
from pathlib import Path

W = Path(__file__).parent

p = W / "pbrnet" / "evaluate.py"
s = p.read_text()
old = """        desc = _descriptors(pts, mode, getattr(model, "needs_stats", False), getattr(model, "needs_colour", False), getattr(model, "needs_texture", False))
        if hasattr(model, "stats"):
            # one thumbnail per set -> 9 predicted output statistics, reused for that set's rows
            thumbs = {e["set"]: DT.load_thumbs(e)[0] for e in DT.load_sets()}
            per_set = {}
            for p in pts:
                n = p["entry"]["set"]
                if n not in per_set:
                    th = torch.from_numpy(thumbs[n]).permute(2, 0, 1)[None].float()
                    th = torch.nn.functional.adaptive_avg_pool2d(th, 32)
                    with torch.no_grad():
                        per_set[n] = model.stats(th).numpy()[0]
            extra = np.stack([per_set[p["entry"]["set"]] for p in pts for _ in range(len(p["ys"]))], 0)
            desc = np.concatenate([np.asarray(desc, dtype=np.float32), extra], 1)"""
new = """        desc = _descriptors(pts, mode, getattr(model, "needs_stats", False), getattr(model, "needs_colour", False), getattr(model, "needs_texture", False))
        desc = with_stats_head(model, desc, pts)"""
assert s.count(old) == 1
p.write_text(s.replace(old, new))
print("evaluate.py deduplicated")

p = W / "find_false_metal.py"
s = p.read_text()
old = """    desc = EV._descriptors(pts, "circular", getattr(model, "needs_stats", False),
                          getattr(model, "needs_colour", False))"""
new = """    desc = EV._descriptors(pts, "circular", getattr(model, "needs_stats", False),
                          getattr(model, "needs_colour", False))
    desc = EV.with_stats_head(model, desc, pts)"""
assert s.count(old) == 1
p.write_text(s.replace(old, new))
print("find_false_metal.py patched")

p = W / "per_set_hold.py"
s = p.read_text()
start = s.index("    if hasattr(model, \"stats\"):")
end = s.index("    model.eval()")
s = s[:start] + "    desc = EV.with_stats_head(model, desc, pts)\n" + s[end:]
p.write_text(s)
print("per_set_hold.py patched")
