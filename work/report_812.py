"""Append 8.12: the one-change-at-a-time ablation of descrnet."""
from pathlib import Path

W = Path(__file__).parent
p = W.parent / "REPORT.md"
s = p.read_text()
anchor = "## 9. Failure log"
assert s.count(anchor) == 1
new = """### 8.12 What each part of `descrnet` is actually worth

`descrnet` was built by changing three things at once - the hint, the 16-unit
bottleneck, and the post-sigmoid affine - which means nothing could be attributed to any of them.
They are separated here, every run on the same recipe (MSE, lr 3e-3, 5 % warm-up, 25 M px, same
splits), holdout sample set:

| change | params | r | a | m | mean | metal MAE |
|---|---|---|---|---|---|---|
| reference architecture (hint, 16, affine) | 163 279 | 0.02072 | 0.01102 | 0.03065 | 0.02080 | 0.0789 |
| hint removed | 163 279 | 0.01892 | 0.01116 | 0.02474 | 0.01827 | 0.0670 |
| bottleneck 16 -> 64 | 166 543 | 0.02125 | 0.01126 | 0.03301 | 0.02184 | 0.0854 |
| affine removed | 163 267 | 0.01955 | 0.01075 | 0.02675 | 0.01902 | 0.0684 |
| hint + affine removed | 163 267 | 0.01831 | 0.01067 | 0.02324 | 0.01875 | 0.0586 |
| all three (`descrnet`) | 166 531 | 0.01708 | 0.01014 | 0.02299 | 0.01673 | 0.0584 |

Three things follow, and none of them was knowable from the bundled run:

1. **Removing the hint is the whole story on metalness** (-19 % metalness MSE on its own), which is
   what it was meant to do: the hint is derived from the ground-truth metalness map, so a model
   trained with it learns to lean on an input that does not exist at test time.
2. **Widening the bottleneck is the one change that is worse on its own** (+5.0 % mean, +7.7 %
   metalness, +8 % metalness MAE). It is still in the shipped model, because in the presence of the
   other two it pays: the full combination is 0.01673 against 0.01827 for the best single change.
3. **The affine removal is a win alone (-8.6 %) and a small drag once the hint is gone** (0.01875
   with the hint, 0.01827 without it). Its justification in the original notes - that it let the
   model emit values needing an inference clamp - was wrong, since a sigmoid cannot emit 0 or 1 and
   float32 saturates it to both anyway. It stays because the shipped combination is the best
   measured configuration, not because removing it is an improvement.

So the honest statement about `descrnet` is: the combination is better than any of its parts, and
only one part - the hint removal - is clearly right on its own. The other two are combination
effects, and the earlier write-up implying that each change paid its way was not supported by the
experiment that was actually run.

## 9. Failure log"""
s = s.replace(anchor, new)
p.write_text(s)
print("added 8.12,", len(s), "bytes")
