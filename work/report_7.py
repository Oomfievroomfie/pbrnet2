"""Mark descrconvgate_stat9 as the current de facto shippable model in the recommendation."""
from pathlib import Path

W = Path(__file__).parent
p = W.parent / "REPORT.md"
s = p.read_text(encoding="utf-8")

start = s.index("## 7. Recommendation")
end = s.index("The rest of this section is unchanged from the previous round")
new = """## 7. Recommendation

**The de facto shippable model is `descrconvgate_stat9`** (`r31_stat9`): the reference model's fixed
multi-octave descriptor, chroma features, a learned 3x3 local operator over the finest 9x9 sampled
grid, a per-channel scaled-sigmoid output head, mix-aware sampling, no fine-patch blur augmentation,
and an image-level metalness gate driven by nine output statistics computed from the image statistics
by a 2 441-parameter head (section 8.16). **186 120 parameters** (+14 % over the reference), 481 s of
training at 25 M pixel presentations - inside both brackets.

| holdout | roughness | AO | metalness | mean | metal MAE | dead pixels |
|---|---|---|---|---|---|---|
| **`descrconvgate_stat9`** | 0.01416 | 0.00984 | **0.01718** | **0.01373** | **0.0367** | **0 %** |
| `descrconvgate` (sigmoid head, earlier pick) | 0.01457 | 0.00959 | 0.01438 | 0.01284 | 0.0391 | 67 % |
| reference model described in `baseline_model_description.md` | 0.01995 | 0.01137 | 0.03339 | 0.02157 | 0.0644 | - |

Why this one rather than the lower aggregate MSE:

* **The sigmoid model's lower metalness MSE is partly made of dead pixels.** 67 % of its metalness
  pixels sit where `d output/d logit < 1e-3` - 76.5 % of the false-metal population - so the error
  cannot pull them back and the model cannot train up (8.13). The shipped head leaves no pixel dead:
  the minimum derivative is 0.0917, and exact 0 and 1 remain reachable at `|logit| ~ 2.4`.
* **It wins on the usable metalness numbers**: metalness MAE 0.0367 against 0.0391, and on the
  all-black painted stool the false metal drops from bright strokes to mostly dark (8.14, 8.16).
* **The statistics prior is computed, not remembered.** The nine numbers come from a head with fewer
  parameters than the 384x9 table it would need to store, so it cannot be a per-material lookup
  (8.16). The memorised variant scores slightly better on this dataset (metalness 0.01668) and is not
  shipped for that reason.
* **Boundary contract unchanged**: the local operator acts on the sampled descriptor grid and the gate
  is image-level, so period-roll equivariance is exact, tiled == whole, and no seam appears (5).

Against the reference model described in `baseline_model_description.md`, this is -34 % mean MSE,
-49 % metalness MSE and -43 % metalness MAE, with the metallicity hint removed.

**Known weaknesses, stated rather than hidden.** The metalness channel still under-reads metal on some
achromatic-metal atlases; the worst-case false-metal area on zero-ground-truth textures is 21.6 % for
the memorised-prior variant and the mean over those textures is ~0 %, so the failures are
concentrated; and the statistics head is a capacity argument, not a cross-validated one, because a
material-level split is not permitted in this protocol.

**Inference.** 5.95 s per 1024x1024 map and 26.88 s at 2048x2048, about 1.9x the reference's cost at
the same output resolution. Peak memory at 2K is 1.83 GB, of which about 0.28 GB is the interpreter
and 573 MB the stored octave pyramid; the description's "low hundreds of MB" is an unmeasured estimate
and section 8.11 gives the levers and their prices (a bit-identical assembly change worth 1.30x at
1K, and two trades that are available but not shipped).

**Earlier pick, kept for the record.** `descrconvgate` (`r18_convgate_noblur`, 184 392 parameters,
484 s, sigmoid head) has the lowest aggregate holdout MSE of anything measured, 0.01285, and its
metalness MSE 0.01438 is the best of any model here. It was the recommendation until the saturation
analysis of 8.13: that score is partly bought by two thirds of its metalness pixels being unable to
receive gradient, and it paints false metal on non-metal materials that the shipped model suppresses.
Anyone prioritising this metric over the imaging behaviour should be aware of exactly that trade.

**If metal-asset correctness dominates and balanced accuracy does not**, `descrcolour` with the
mix-aware sampler (section 8.2) remains a candidate: -28 % to -31 % metalness MAE on the cauldron and
the lantern, at the cost of a worse aggregate and worse behaviour on grey uniform surfaces. That is a
product decision, not a clear win.

"""
s = s[:start] + new + s[end:]
p.write_text(s, encoding="utf-8")
print("recommendation rewritten;", len(s), "bytes")
