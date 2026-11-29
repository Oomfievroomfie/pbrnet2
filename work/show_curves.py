import json
import sys
from pathlib import Path

RUNS = Path(__file__).resolve().parent.parent / "runs"
for t in sys.argv[1:]:
    print("==", t)
    p = RUNS / t / "curve.json"
    if not p.exists():
        print("  (no curve)")
        continue
    for r in json.loads(p.read_text()):
        mse = [round(x, 5) for x in r["macro_mse"]]
        print(
            f"{r['step']:6d} {r['px']/1e6:6.1f}M {r['t']:7.1f}s "
            f"macMSE={r['macro_mse_all']:.5f} macMAE={r['macro_mae_all']:.4f} mse={mse}"
        )
