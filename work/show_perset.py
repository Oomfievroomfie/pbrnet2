import json
from pathlib import Path

d = json.loads((Path(__file__).resolve().parent.parent / "runs" / "final_results.json").read_text())
tags = ["r4_baseline", "r4_descrnet", "r5_msunet_sm", "r5_pyrconv_sm", "r6_descrglobal"]
labels = ["base", "descrnet", "msunet", "pyrconv", "dglobal"]
for channel, name in ((2, "metalness"), (0, "roughness"), (1, "AO")):
    print("=" * 30, name, "holdout per-set MSE")
    sets = sorted(d["r4_baseline"]["hold"]["per_set"])
    print(f"{'set':26s}" + "".join(f"{l:>10s}" for l in labels))
    for s in sets:
        row = "".join(f"{d[t]['hold']['per_set'][s]['mse'][channel]:10.4f}" for t in tags)
        print(f"{s:26s}" + row)
    print()
