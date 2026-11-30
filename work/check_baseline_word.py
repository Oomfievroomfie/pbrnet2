"""Every use of the word baseline must refer to the reference model from the description."""
s = open("../REPORT.md", encoding="utf-8").read()
ok_markers = ("baseline_model_description", "`baseline`", "reference", "retrained")
bad = []
for n, line in enumerate(s.splitlines(), 1):
    low = line.lower()
    if "baseline" in low and not any(k in low for k in ok_markers):
        bad.append((n, line.strip()[:100]))
print("lines using 'baseline' without referring to the reference model:", len(bad))
for n, l in bad[:12]:
    print(f"  {n}: {l}")
