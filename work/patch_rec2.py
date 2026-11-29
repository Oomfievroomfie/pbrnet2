from pathlib import Path

p = Path(__file__).resolve().parent.parent / "REPORT.md"
s = p.read_text()

old = "**Ship `descrgate_mixw`** - `descrnet` plus the chroma features (8.1), the mix-aware sampler\n(8.2) and the image-level metalness gate (8.7). 173 508 parameters, 309 s of training, so inside\nboth brackets."
new = """**Ship `descrconvgate`** (`r18_convgate_noblur`): the reference model's fixed multi-octave
descriptor, plus chroma features, a learned 3x3 local operator over the finest 9x9 sampled grid, an
image-level metalness gate, mix-aware sampling and no fine-patch blur augmentation. 184 392
parameters (+13 % over the reference), 484 s of training at 25 M pixel presentations - inside both
brackets."""
assert old in s, "header"
s = s.replace(old, new, 1)

old = """* Holdout mean MSE 0.01477 against `descrnet`'s 0.01674, and metalness MSE 0.01648 against 0.02299 -
  a 28 % reduction in the priority channel, since a wrong metalness map makes a texture unusable.
  Metalness MAE 0.0444 against 0.0584."""
new = """* Holdout mean MSE 0.01285 (0.01328 on seed 1) against the retrained reference's 0.02157 and the
  round-1 best `descrnet`'s 0.01674 - 40 % and 23 % lower.
* Metalness MSE 0.01438 (0.01555 on seed 1) against 0.03339 for the reference and 0.02299 for
  `descrnet`, i.e. -57 % and -37 %, with metalness MAE 0.0391 against 0.0644. This is the priority
  channel: a wrong metalness map makes a texture unusable while a mediocre roughness map does not.
* Reflected in the images, not just the numbers: the brass cauldron's body is bright and contiguous
  with a clean background, the brass lantern's non-metal rectangles are black, and the worst false
  metal on non-metal materials roughly halved (28.6 % -> 14.6 % of the image)."""
assert old in s, "numbers"
s = s.replace(old, new, 1)
p.write_text(s)
print("updated the recommendation")
