"""Dump a real albedo as raw RGBA at a chosen size, for the node timing harnesses."""
import sys
from pathlib import Path

import numpy as np
from PIL import Image

img = Image.open(sys.argv[1]).convert("RGB").resize((int(sys.argv[3]), int(sys.argv[3])), Image.BILINEAR)
a = np.asarray(img, dtype=np.uint8)
rgba = np.concatenate([a, np.full((a.shape[0], a.shape[1], 1), 255, np.uint8)], 2)
Path(sys.argv[2]).write_bytes(rgba.tobytes())
print(f"wrote {sys.argv[2]} {a.shape[1]}x{a.shape[0]} from {img.size}")
