import json

d = json.load(open("../runs/final_results.json"))
for k in sorted(d):
    if "descrnet" in k or "baseline" in k:
        v = d[k]
        h = v.get("hold", v)
        mse = [round(x, 5) for x in h["mse"]]
        mae = [round(x, 5) for x in h["mae"]]
        print(f"{k:22s} mean {sum(h['mse']) / 3:.5f}  mse {mse}  metal_mae {mae[2]:.4f}")
