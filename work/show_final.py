import json
import sys
from pathlib import Path

p = Path(__file__).resolve().parent.parent / "runs" / "final_results.json"
d = json.loads(p.read_text())
for k, v in d.items():
    h = v["hold"]
    dv = v["dev"]
    print("=" * 100)
    print(f"{k}  model={v['model']}  params={v['n_params']:,}  which={v.get('which')}")
    print(f"  dev  pooled MAE {[round(x,4) for x in dv['mae']]}  MSE {[round(x,5) for x in dv['mse']]}")
    print(f"  dev  macro  MAE {[round(x,4) for x in dv['macro_mae']]}  MSE {[round(x,5) for x in dv['macro_mse']]}")
    print(f"  hold pooled MAE {[round(x,4) for x in h['mae']]}  MSE {[round(x,5) for x in h['mse']]}")
    print(f"  hold macro  MAE {[round(x,4) for x in h['macro_mae']]}  MSE {[round(x,5) for x in h['macro_mse']]}")
