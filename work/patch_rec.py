from pathlib import Path

p = Path(__file__).resolve().parent.parent / "REPORT.md"
s = p.read_text()

old = "**Ship `descrcolour`** - `descrnet` plus 27 explicit chroma features (section 8)."
new = (
    "**Ship `descrgate_mixw`** - `descrnet` plus the chroma features (8.1), the mix-aware sampler\n"
    "(8.2) and the image-level metalness gate (8.7). 173 508 parameters, 309 s of training, so inside\n"
    "both brackets."
)
assert old in s, "header"
s = s.replace(old, new, 1)

old = """* Lower holdout mean MSE than `descrnet` on both seeds tried: 0.01637 and 0.01630 against 0.01674
  and 0.01659, and lower on all three channels."""
new = """* Holdout mean MSE 0.01477 against `descrnet`'s 0.01674, and metalness MSE 0.01648 against 0.02299 -
  a 28 % reduction in the priority channel, since a wrong metalness map makes a texture unusable.
  Metalness MAE 0.0444 against 0.0584."""
assert old in s, "numbers"
s = s.replace(old, new, 1)
p.write_text(s)
print("updated the recommendation")
