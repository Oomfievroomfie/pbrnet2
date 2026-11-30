"""Test the kernels at several pixels, including corners and edges."""
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "web" / "_test"
pixels = [(40, 30), (0, 0), (95, 95), (0, 60), (60, 0), (12, 84)]
fails = 0
for px, py in pixels:
    d = subprocess.run([sys.executable, str(ROOT / "work" / "dump_expected_feat.py"), str(px), str(py)],
                       capture_output=True, text=True)
    if d.returncode:
        print("dumper failed:", d.stderr[-500:])
        break
    r = subprocess.run(["node", str(ROOT / "web" / "test_kernels.mjs"),
                        str(OUT / "weights_r33_stat9hint2.json"), str(ROOT / "web" / "pbr_kernels.wasm"),
                        str(OUT / "crop_AA3_cauldron.rgba"), "96", "96",
                        str(OUT / "expected_feat.json")], capture_output=True, text=True)
    ok = "KERNELS OK" in r.stdout
    print(f"pixel ({px},{py}): {'OK' if ok else 'FAIL'}")
    if not ok:
        fails += 1
        print(r.stdout[-800:])
print("all pixels ok" if not fails else f"{fails} pixels failed")
sys.exit(1 if fails else 0)
