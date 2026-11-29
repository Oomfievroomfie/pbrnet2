"""Evaluator: append the predicted per-material output statistics for models that use them."""
from pathlib import Path

p = Path(__file__).parent / "pbrnet" / "evaluate.py"
s = p.read_text()

old = """    if is_base:
        desc = _descriptors(pts, mode, getattr(model, "needs_stats", False), getattr(model, "needs_colour", False))"""
new = """    if is_base:
        desc = _descriptors(pts, mode, getattr(model, "needs_stats", False), getattr(model, "needs_colour", False))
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
assert old in s
s = s.replace(old, new)
p.write_text(s)
print("patched evaluate.py for the statistics head")
