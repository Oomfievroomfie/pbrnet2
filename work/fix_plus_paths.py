"""data_plus/sets.json must point the 384 base sets at data/cache, which is where their caches live."""
import json
import pathlib

dst = pathlib.Path("data_plus")
base = pathlib.Path("data")
sets = json.loads((dst / "sets.json").read_text())
moved = 0
for e in sets:
    p = pathlib.Path(e["cache"])
    if p.parent.name == "cache" and not (dst / p).exists():
        e["cache"] = str(pathlib.Path("..") / "data" / p)
        moved += 1
(dst / "sets.json").write_text(json.dumps(sets, indent=1))
print(f"sets {len(sets)}: {moved} point at ../data/cache, {len(sets) - moved} stay in data_plus/cache")
print("all resolve:", all((dst / e["cache"]).exists() for e in sets))
