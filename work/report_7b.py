"""Update section 7 to ship descrconvgate_stat9hint2, which carries the control channel."""
from pathlib import Path

W = Path(__file__).parent
p = W.parent / "REPORT.md"
s = p.read_text(encoding="utf-8")

start = s.index("## 7. Recommendation")
end = s.index("**Known weaknesses, stated rather than hidden.**")
new = """## 7. Recommendation

**The de facto shippable model is `descrconvgate_stat9hint2`** (`r33_stat9hint2`): the reference
model's fixed multi-octave descriptor, chroma features, a learned 3x3 local operator over the finest
9x9 sampled grid, a per-channel scaled-sigmoid output head, mix-aware sampling, no fine-patch blur
augmentation, an image-level metalness gate driven by nine output statistics computed from the image
statistics (8.16), and the **metallicity hint as a control channel that can override the gate** (8.17).
**186 440 parameters** (+14 % over the reference model), 525 s of training at 25 M pixel
presentations - inside both brackets.

| mode | r | a | m | mean | metal MAE |
|---|---|---|---|---|---|
| bulk, hint = 0.5 | 0.01483 | 0.01020 | **0.01526** | **0.01343** | **0.0303** |
| manual, hint = 0 or 1 | a monotone, material-wide shift of metallicity (table in 8.17): hint 0 zeroes metalness on every material, hint 1 lifts materials the pixel model calls non-metal | | | | |
| reference model described in `baseline_model_description.md` | 0.01995 | 0.01137 | 0.03339 | 0.02157 | 0.0644 |

Why this one:

* **It is the only model here that supports the tool's full workflow.** The manual pass is what makes
  the tool usable on the materials that matter - the ones the bulk pass gets wrong - and this is the
  only candidate whose hint actually overrides the pixels in both directions (8.17). Earlier models in
  this study had the hint erased by the conv branch.
* **Bulk accuracy is the best of the live-gradient models**: mean 0.01343 against 0.01354 for the
  no-override variant and 0.01373 for the version with no hint at all, with metalness MAE 0.0303
  against 0.0367 without the hint.
* **No dead pixels.** The scaled head leaves the minimum `d output/d logit` at 0.0917 across every
  pixel, so the model can still be trained further, unlike the sigmoid variant whose lower aggregate
  MSE is partly made of two thirds of its metalness pixels being unable to receive gradient (8.13).
* **Boundary contract unchanged**: the local operator acts on the sampled descriptor grid and the gate
  is image-level, so period-roll equivariance is exact, tiled == whole, and no seam appears (5).

"""
s = s[:start] + new + s[end:]

old_weak = s.index("**Known weaknesses, stated rather than hidden.**")
old_end = s.index("**Inference.**", old_weak)
weak = """**Known weaknesses, stated rather than hidden.** Metalness still under-reads some achromatic-metal
atlases at hint 0.5; the worst-case false-metal area on zero-ground-truth textures is concentrated in a
handful of materials rather than spread; the statistics head is a capacity argument rather than a
cross-validated one, because a material-level split is not permitted in this protocol; and the hint's
manual-mode behaviour is verified by its response and by eye, not by an error metric, because there is
no ground truth for "this wood is really metal".

"""
s = s[:old_weak] + weak + s[old_end:]
p.write_text(s, encoding="utf-8")
print("section 7 updated;", len(s), "bytes")
