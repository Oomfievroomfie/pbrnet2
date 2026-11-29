from pbrnet import data as DT

splits = DT.make_splits()
for name in ("dev", "holdout"):
    print("=" * 20, name)
    for e in splits[name]:
        tag = ("AO" if e["has_ao"] else "--") + ("/M" if e["has_metalness"] else "/-")
        print(f"  {e['set']:28s} {e['width']}x{e['height']:<5d} {tag}")
