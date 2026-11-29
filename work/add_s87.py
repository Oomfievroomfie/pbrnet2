import sys
from pathlib import Path

p = Path(__file__).resolve().parent.parent / "REPORT.md"
s = p.read_text()
anchor = "## 9. Failure log"
NEW = '''### 8.7 Second batch of interventions, aimed at false metal on non-metallic materials

Rendered specifically the materials whose ground-truth metalness is zero and where the model puts the
most metal (`work/find_false_metal.py` -> `look/false_metal_*.png`). The worst offenders are bright,
high-contrast, non-metallic surfaces - a painted wooden stool, paving stones, fur, leaves, snow,
bricks, a kite shield - where 15-29 % of the image is called metal. Not speckle: large coherent
regions. The cue the model is using is *specularity / absolute brightness*.

Four interventions, all inside the parameter and compute brackets:

| | params | train wall | hold mean MSE | metalness MSE | false-metal area on the worst zero-GT textures |
|---|---|---|---|---|---|
| `descrnet` | 166 531 | 296 s | 0.01674 | 0.02299 | - |
| `descrcolour` | 171 715 | 299 s | 0.01637 | 0.02242 | - |
| `descrcolour_mixw` | 171 715 | 290 s | 0.01822 | 0.02506 | 25.3 / 22.8 / 22.0 / 17.5 % |
| `descrcolour_mixw_expo` | 171 715 | 375 s | (monitor only) | - | 24.4 / 24.3 / 19.4 / 18.0 % |
| **`descrgate_mixw`** | **173 508** | **309 s** | **0.01477** | **0.01648** | 28.6 / 19.2 / 17.7 / 15.4 % |
| `descrstat_mixw` | 182 520 | 494 s | 0.01809 | 0.02468 | - |

**Kept: `descrgate_mixw`** - an image-level scalar gate `p_metal = q_metal * s(material)`, with `s`
predicted from the per-material octave statistics and supervised by a per-material "contains metal"
label. 173 508 params, 309 s. It is the best model on both the balanced metric (0.01477 against
`descrnet`'s 0.01674) and, more importantly, on the priority channel: **metalness MSE 0.01648 against
0.02299, a 28 % reduction**, and metalness MAE 0.0444 against 0.0584. Without the mix-aware sampler
the gate collapses toward the majority "no metal" class and metalness gets worse (0.03126), so the
two go together.

**Rejected: photometric jitter** (`--expo`, global gain 0.55-1.5 and gamma 0.7-1.45 on the sampled
colour). It was aimed at exactly the brightness cue and did not move the false-metal area (24 %/24 %
on fur and a book, 19 % on the stool), and it made the aggregate worse. Rejected.

**Rejected: the statistics head** as specified - a 32x32 thumbnail through a small conv stack,
predicting (mean, std, MAD) of each output map = 9 numbers, fed into the first layer, with the
head trained by an auxiliary loss against the true per-material statistics and 15 % conditioning
dropout to stop the trunk depending on it. It lands at 0.01809 hold mean MSE, no better than the
`mixw` control it was added to (0.01822) and worse than the gate, and it costs 494 s against 296 s
because the head runs on 1024 thumbnails per step. The idea is sound - a per-material prior on the
*output* distribution - but at this data size it does not pay for itself.

**What is still not fixed, and the evidence.** Even with the gate, bright non-metallic materials keep
15-29 % false metal area. The gate is supposed to drive those to zero and does not, which means the
per-material octave statistics do not separate "bright snow" or "bright fur" from a metal material -
so a coarser per-material decision cannot succeed where the per-pixel field fails. The next thing I
would try is not another conditioning path but removing the brightness confound from the input
representation itself (chromaticity / illumination-normalised samples), because the rendered evidence
says the label is being read off brightness across every model variant tried.

'''
s = s[: s.index(anchor)] + NEW + s[s.index(anchor) :]
p.write_text(s)
print("added section 8.7")
