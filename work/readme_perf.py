from pathlib import Path

p = Path("web/README.md")
s = p.read_text(encoding="utf-8")
old = """## Performance

~150 us/px, dominated by building features in JavaScript; the WASM matmuls account for ~22 % of the
time. At the default "every 2nd pixel" a 1K image takes a few seconds. Moving the descriptor and
pyramid into hand-written WASM is the next step if this needs to be fast on large images."""
assert s.count(old) == 1
new = """## Performance and streaming

~150 us/px, dominated by building features in JavaScript; the hand-written WASM matmuls account for
~22 % of that.

The page streams rather than blocking: `prepare()` does the per-image work, `step(n)` processes lattice
rows, and the UI calls it from a requestAnimationFrame loop with an 11 ms budget per frame, so the
progress bar moves, the maps redraw from the partial lattice every frame, and Cancel stops at a frame
boundary while still returning what was computed. `PBR.lattice()` exposes the coarse buffer for that
preview.

`web/pbr_kernels.c` (built by `web/build_kernels.ps1`) is a C transcription of the geometry kernels -
extended image, compact pyramid, descriptor, chroma, local operator, whole-image statistics - with every
size passed as an argument. Its pyramid and statistics match PyTorch to 5e-6 in node, but the per-pixel
descriptor path is not wired into the page yet, which still uses the verified JavaScript feature
builder. Wiring it, and moving the descriptor itself into WASM, is the outstanding performance work."""
p.write_text(s.replace(old, new), encoding="utf-8")
print("README updated")
