"""Load every file in inputs/ and report the ones that cannot be decoded.

A file that will not decode is a defect in the supplied data, not something to skip: the build stops
when it hits one, and this prints the whole list so it can be fixed at the source in one pass.
"""
import sys
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
INPUTS = ROOT / "inputs"

bad = []
for i, p in enumerate(sorted(INPUTS.iterdir()), 1):
    if not p.is_file():
        continue
    try:
        with Image.open(p) as im:
            im.load()
            im.convert("RGB" if "color" in p.stem.lower() else "L")
    except Exception as exc:
        bad.append((p.name, type(exc).__name__, str(exc)))
    if i % 200 == 0:
        print(f"  checked {i}", flush=True)

print(f"\nfiles checked: {i}, undecodable: {len(bad)}")
for name, kind, msg in bad:
    print(f"  {name:44s} {kind}: {msg}")
sys.exit(1 if bad else 0)
