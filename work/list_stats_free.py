"""Which registered models consume the per-set statistics table, and which do not?

Every gate-bearing model in this repo reads the 54-number per-set statistics (`needs_stats = True`,
`gate_dim = 54`), so a canary ablation that removes the fingerprint needs a model that has no gate, or a
gate fed from the sample's own pixels. This lists the candidates and their input widths.
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "work"))
from pbrnet import models as M  # noqa: E402

NAMES = ["descrnet", "descrcolour", "descrcolour_mixw", "descrgate_mixw", "descrconv",
         "descrconv_noblur", "descrconvgate", "descrconvgate_noblur",
         "descrconvgate_stat9hint2st2", "descrconvgate_stat9hint2"]


def main():
    rows = []
    for n in NAMES:
        try:
            m = M.build(n)
        except Exception as e:                                  # noqa: BLE001
            print(f"{n:30s} build error: {e}")
            continue
        p = sum(q.numel() for q in m.parameters())
        rows.append((n, p, getattr(m, "needs_stats", False), getattr(m, "pre_end", None),
                     getattr(m, "in_dim", None), hasattr(m, "gate")))
    print(f"{'model':30s} {'params':>7s} {'stats?':>7s} {'pre_end':>8s} {'in_dim':>7s} {'gate':>5s}")
    for r in rows:
        print(f"{r[0]:30s} {r[1]:7d} {str(r[2]):>7s} {str(r[3]):>8s} {str(r[4]):>7s} {str(r[5]):>5s}")
    print("\nno-stats candidates (everything they consume is derived from the sample's own pixels):")
    for r in rows:
        if not r[2]:
            print(f"  {r[0]}  ({r[1]} params)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
