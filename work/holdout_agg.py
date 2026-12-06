import json

rows = json.load(open("runs/holdout_compare/metrics.json"))
chs = ["rough", "ao", "metal"]
for c in chs:
    sets = [r for r in rows if c in r["channels"]]
    if not sets:
        continue
    for t in ("ship", "block"):
        vals = [r[t]["mse"][r["channels"].index(c)] for r in sets if t in r]
        maes = [r[t]["mae"][r["channels"].index(c)] for r in sets if t in r]
        print(f"{c:6s} {t:5s} n={len(vals):2d} MSE {sum(vals)/len(vals):.4f}  MAE {sum(maes)/len(maes):.4f}")
print()
for t in ("ship", "block"):
    vals = [r[t]["mean_mse"] for r in rows if t in r]
    print(f"{t:5s} mean over sets {sum(vals)/len(vals):.4f}")
