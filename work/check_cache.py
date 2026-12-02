"""Check every cached set file loads, and report the ones that do not.

A `BadZipFile: Bad CRC-32` from `DT.load_arrays` means a partially written `data/cache/<set>.npz` - the
build was interrupted at some point. Those files need rebuilding (`work/build_cache.py`), and a truncated
one silently poisons anything that reads it, so this lists them rather than guessing which set failed.

Usage: python work/check_cache.py
"""
import sys
import zipfile
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "work"))
from pbrnet import data as DT  # noqa: E402

KEYS = ("albedo", "roughness", "ao", "metalness")


def main():
    sets = DT.load_sets()
    bad, ok = [], 0
    for e in sets:
        p = DT.DATA / e["cache"]
        try:
            with np.load(p) as z:
                for k in KEYS:
                    a = z[k]
                    if a.size == 0:
                        raise ValueError(f"empty {k}")
            ok += 1
        except (zipfile.BadZipFile, OSError, ValueError, KeyError) as exc:
            bad.append((e["set"], str(p), repr(exc)))
    print(f"{ok}/{len(sets)} cache files load")
    for name, p, exc in bad:
        print(f"  BAD {name:24s} {p}  {exc}")
    # the consolidated flat memmaps are read by the sampler, so check them too
    flat = DT.DATA / "flat"
    if (flat / "index.json").exists():
        for f in sorted(flat.glob("*.npy")):
            try:
                a = np.load(f, mmap_mode="r")
                print(f"  flat {f.name}: {a.shape} {a.dtype}")
            except Exception as exc:                       # noqa: BLE001
                print(f"  flat {f.name}: FAILED {exc!r}")
                bad.append((f.name, str(f), repr(exc)))
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
