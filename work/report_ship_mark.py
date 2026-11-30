"""Make the shippable marking consistent: the hint-carrying model, named everywhere."""
from pathlib import Path

W = Path(__file__).parent
p = W.parent / "REPORT.md"
s = p.read_text(encoding="utf-8")
edits = 0


def sub(old, new, count=1):
    global s, edits
    assert s.count(old) == count, (old[:60], s.count(old))
    s = s.replace(old, new)
    edits += 1


# 1. an explicit marker at the top, so the shippable is unambiguous without reading section 7
sub("""**Protocol correction.** An earlier version of this work used a material-disjoint split (38 dev /""",
    """**Shippable model.** `descrconvgate_stat9hint2` (`r33_stat9hint2`, 186 440 parameters, 525 s):
the reference model's descriptor plus chroma, a learned local operator, a per-channel scaled-sigmoid
head, a gate driven by nine computed output statistics, and the metallicity hint as a control channel
that overrides the gate at hint 0 or 1 and is neutral at 0.5. Bulk holdout mean MSE 0.01343,
metalness MAE 0.0303, zero dead pixels. Section 7 has the details and the alternatives; section 8.17
has the hint's measured behaviour.

**Protocol correction.** An earlier version of this work used a material-disjoint split (38 dev /""")

# 2. the sigmoid is an earlier pick, not the shipped head
sub("""| **sigmoid (shipped)** | 0.01457 | 0.00959 | **0.01438** | **0.01284** | 0.0391 | 3.5 % | **0.2032** | **14.6 %** |""",
    """| sigmoid (earlier pick) | 0.01457 | 0.00959 | **0.01438** | **0.01284** | 0.0391 | 3.5 % | **0.2032** | **14.6 %** |""")
sub("""What each one did, and why none is shipped:""",
    """What each one did, and why the shipped head is the scaled sigmoid and none of these:""")
sub("""everywhere, the shipped sigmoid model paints mid-grey metal strokes across the whole plank, the""",
    """everywhere, the earlier sigmoid model paints mid-grey metal strokes across the whole plank, the""")
sub("""worst-case false-metal area is still worse than the shipped model's (21.6 % on `PavingStones115A`""",
    """worst-case false-metal area is still worse than the earlier sigmoid model's (21.6 % on `PavingStones115A`""")

# 3. the stale claim about the hint not existing at test time, in the recommendation tail
sub("""* Removes the reference model's worst deployment wart: the metallicity hint is derived from the
  ground-truth metalness map, cannot exist at test time, and leaves the shipped reference trained on
  an input distribution it will never see. `descrnet` never sees it and does better.""",
    """* Removes the reference model's helper input entirely. This report previously called that helper
  "an input that cannot exist at test time"; section 8.17 corrects that - at test time the hint is the
  operator's manual override, and removing it costs a required feature. What the removal does establish
  is that the *bulk* path does not need it: at hint 0.5 this line of models reaches the reference's
  accuracy from pixels alone, so the hint's value is the manual pass, not the bulk pass.""")

p.write_text(s, encoding="utf-8")
print(f"applied {edits} edits; {len(s)} bytes")
