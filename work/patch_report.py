from pathlib import Path

p = Path(__file__).resolve().parent.parent / "REPORT.md"
s = p.read_text()

old = "| 3 | `msunet` | 198 011 | +21.3 % |"
new = (
    "| 3 | `descrcolour` | 171 715 | +5.2 % | `descrnet` + 27 explicit chroma features (section 8.1) |\n"
    "| 4 | `msunet` | 198 011 | +21.3 % |"
)
assert old in s, "table row 3"
s = s.replace(old, new, 1)
s = s.replace("| 4 | `pyrconv` | 149 435 | -8.5 % |", "| 5 | `pyrconv` | 149 435 | -8.5 % |", 1)
s = s.replace("| 5 | `dilated` | 165 635 | +1.4 % |", "| 6 | `dilated` | 165 635 | +1.4 % |", 1)

old = "**Ship `descrnet`.**"
new = """**Ship `descrcolour`** - `descrnet` plus 27 explicit chroma features (section 8).

* 171 715 parameters (+5.2 % over the reference) and 299 s of training at the same 25 M pixel
  budget, so it is inside both brackets.
* Lower holdout mean MSE than `descrnet` on both seeds tried: 0.01637 and 0.01630 against 0.01674
  and 0.01659, and lower on all three channels.
* The image-level reason to prefer it is the one that matters for usability: the brass atlas whose
  two large non-metal rectangles `descrnet` painted as metal now comes out black in the right
  places, and the cauldron body stops reading darker than its own background.
* Its known regression is on achromatic metals (a steel atlas darkens), because the added features
  make "desaturated means non-metal" easy to learn. That is the argument for the next structural
  step in section 8.5, not for more feature engineering.

**If metal-asset correctness dominates and balanced accuracy does not**, `descrcolour` with the
mix-aware sampler (section 8.2) is the better tool: -28 % to -31 % metalness MAE on the cauldron and
the lantern, at the cost of a worse aggregate (0.01822 vs 0.01637) and worse behaviour on grey
uniform surfaces. That is a product decision rather than a clear win, and I would not ship it without
a per-texture report on the asset mix actually being processed.

The rest of this section is unchanged from the previous round and applies equally to
`descrcolour`:

"""
assert old in s, "recommendation header"
s = s.replace(old, new, 1)
p.write_text(s)
print("updated sections 2 and 7")
