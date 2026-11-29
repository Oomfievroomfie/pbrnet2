import glob
import json

for f in sorted(glob.glob("runs/boundary_*.json")):
    d = json.loads(open(f).read())
    if "radius" not in d:
        continue
    t = d["tests"]
    print(f"### {d['model']}  params={d['params']:,} radius={d['radius']} period={d['period']}")
    print("  resolution/range failures:", t["resolution_and_range"]["failures"])
    print("  wrap period rolls ok:", t["wrap_equivariance_period_ok"],
          [round(x[2], 7) for x in t["wrap_equivariance_period_rolls"]])
    print("  wrap 1px shifts:", [round(x[2], 4) for x in t["wrap_equivariance_1px_shifts"]])
    print("  locality:", {k: round(v, 8) for k, v in t["locality_probe_maxabs"].items()},
          "ok", t["locality_ok"])
    print("  tile==whole:", t["tile_vs_whole_maxabs"])
    s = t["seam"]
    print("  seam ratio  circ h/w:", round(s["circular"]["ratio_h"], 2), round(s["circular"]["ratio_w"], 2),
          " repl:", round(s["replicate"]["ratio_h"], 2), round(s["replicate"]["ratio_w"], 2),
          " GT:", round(s["gt"]["ratio_h"], 2), round(s["gt"]["ratio_w"], 2))
    print("  border band:", {k: {kk: round(vv, 2) for kk, vv in v.items()} for k, v in t["border_band"].items()})
    print()
