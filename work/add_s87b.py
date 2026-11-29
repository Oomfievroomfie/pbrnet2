from pathlib import Path

p = Path(__file__).resolve().parent.parent / "REPORT.md"
s = p.read_text()

old = "| `descrstat_mixw` | 182 520 | 494 s | 0.01809 | 0.02468 | - |"
new = (
    "| `descrstat_mixw` | 182 520 | 494 s | 0.01809 | 0.02468 | - |\n"
    "| `descrgas_mixw` (gate + statistics head + chroma) | 184 313 | 499 s | 0.01529 | 0.01828 | - |"
)
assert old in s, "table row"
s = s.replace(old, new, 1)

old = """**What is still not fixed, and the evidence.**"""
new = """**Stacking them does not add.** `descrgas_mixw` puts the statistics head and the gate in one model
(184 313 params, 499 s): holdout mean MSE 0.01529 and metalness 0.01828, i.e. worse than the gate
without the statistics head (0.01477 / 0.01648). The two mechanisms overlap - both are per-material
priors, one on the output distribution and one on a single scalar - so the second buys nothing and
costs 190 s of extra training and 1 800 parameters. The gate alone is the one to keep.

The statistics head was also tried with conditioning dropout (15 %) and without it; dropout was
removed because at this model size it only costs capacity, and the numbers above are the
dropout-free ones.

**What is still not fixed, and the evidence.**"""
assert old in s, "conclusion anchor"
s = s.replace(old, new, 1)
p.write_text(s)
print("added the combined-model result to section 8.7")
