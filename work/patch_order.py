"""One assembly order for the evaluator: descriptor -> chroma -> per-material stats.

The trainer appends chroma before the stats block, and DescrGateNet slices the last 54 columns for
its gate, so the evaluator has to use the same order.
"""
from pathlib import Path

p = Path(__file__).parent / "pbrnet" / "evaluate.py"
s = p.read_text()

start = s.index("    if f.exists() and (not stats or sf.exists()):")
end = s.index("def evaluate(model, spec_name, splits")
old = s[start:end]

new = '''    def _assemble(arr672):
        out = np.asarray(arr672, dtype=np.float32)
        if colour:
            out = np.concatenate([out, D.colour_feats(torch.from_numpy(out)).numpy()], 1)
        if stats:
            out = np.concatenate([out, np.load(sf)], 1)
        return out

    if f.exists() and (not stats or sf.exists()):
        return _assemble(np.load(f, mmap_mode="r"))
    # NOTE: `points` is one entry per crop (each carrying `npx` pixels), and
    # `_points` emits them grouped by set in increasing order, so concatenating per-set
    # chunks reproduces the point order exactly.
    chunks = []
    byset = {}
    for i, p in enumerate(points):
        byset.setdefault(p["entry"]["set"], []).append(i)
    for sname, idxs in byset.items():
        alb, *_ = DT.load_arrays(points[idxs[0]]["entry"])
        img = torch.from_numpy(alb.astype(np.float32) / 255.0).permute(2, 0, 1)
        H, W = img.shape[-2:]
        pyr = D.build_pyramid(D.extend_img(img[None], mode), mode)
        for i in idxs:
            p = points[i]
            chunks.append(
                D.sample_exact(
                    pyr,
                    torch.as_tensor(p["ys"]).long(),
                    torch.as_tensor(p["xs"]).long(),
                    H,
                    W,
                    mode,
                    torch.full((len(p["ys"]),), 0.5),
                ).numpy()
            )
    arr = np.concatenate(chunks, 0).astype(np.float16)
    np.save(f, arr)
    if stats:
        tab = _setstats(mode)
        st = np.stack([tab[p["entry"]["set"]] for p in points for _ in range(len(p["ys"]))], 0).astype(np.float32)
        np.save(sf, st)
    return _assemble(arr)


'''
s = s[:start] + new + s[end:]
p.write_text(s)
print("rewrote _descriptors")
