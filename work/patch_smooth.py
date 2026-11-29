"""Add a coarse-scale metalness target to the pool, and a matching auxiliary loss term.

The rendered failure on uniform textures (Bricks049, AHT_rough_wood, both with GT metalness 0)
is a field of relief-correlated speckle: the per-pixel loss never asks for metalness to be
*constant* over a region. Supervising metalness against a locally averaged target asks for exactly
that, while the per-pixel term keeps boundaries sharp on the mixed-metal assets.
"""
from pathlib import Path

W = Path(__file__).parent

# ---- build_pool: also write the smoothed metalness targets ---------------------------
p = W / "build_pool.py"
s = p.read_text()
old = """    sid = np.lib.format.open_memmap(OUT / "set.npy", mode="w+", dtype=np.int32, shape=(total,))"""
new = """    sid = np.lib.format.open_memmap(OUT / "set.npy", mode="w+", dtype=np.int32, shape=(total,))
    ms = np.lib.format.open_memmap(OUT / "metal_smooth.npy", mode="w+", dtype=np.float16, shape=(total, 2))"""
assert old in s, "pool memmap"
s = s.replace(old, new)

old = """            t = torch.from_numpy(mp[ys.numpy(), xs.numpy()])
            rows.append((d.numpy().astype(np.float16), t.numpy().astype(np.float16)))"""
new = """            t = torch.from_numpy(mp[ys.numpy(), xs.numpy()])
            # metalness averaged over 4x4 and 8x8 boxes centred on the pixel
            mt = torch.from_numpy(mp[..., 2])[None, None]
            sm = []
            for k in (4, 8):
                bl = torch.nn.functional.avg_pool2d(
                    torch.nn.functional.pad(mt, (k // 2,) * 4, mode="replicate"), k, 1
                )[0, 0]
                sm.append(bl[ys, xs])
            rows.append((d.numpy().astype(np.float16), t.numpy().astype(np.float16),
                         torch.stack(sm, 1).numpy().astype(np.float16)))"""
assert old in s, "pool rows"
s = s.replace(old, new)

old = """        d = np.concatenate([r[0] for r in rows], 0)
        t = np.concatenate([r[1] for r in rows], 0)
        k = len(d)"""
new = """        d = np.concatenate([r[0] for r in rows], 0)
        t = np.concatenate([r[1] for r in rows], 0)
        sm = np.concatenate([r[2] for r in rows], 0)
        k = len(d)"""
assert old in s, "pool concat"
s = s.replace(old, new)

old = """        sid[pos : pos + k] = si"""
new = """        sid[pos : pos + k] = si
        ms[pos : pos + k] = sm"""
assert old in s, "pool store"
s = s.replace(old, new)

old = """    sid.flush()"""
new = """    sid.flush()
    ms.flush()"""
assert old in s, "pool flush"
s = s.replace(old, new)
p.write_text(s)
print("patched build_pool.py")

# ---- train.py: batcher returns the smoothed target, loss gains a term ---------------
p = W / "train.py"
s = p.read_text()
old = """        self.setidx = np.load(POOL / "set.npy")
        self.gstats = np.load(ROOT / "data" / "gstats.npy")"""
new = """        self.setidx = np.load(POOL / "set.npy")
        self.gstats = np.load(ROOT / "data" / "gstats.npy")
        msp = POOL / "metal_smooth.npy"
        self.msmooth = np.load(msp) if msp.exists() else None"""
assert old in s, "pool load"
s = s.replace(old, new)

old = """        if self.stats:
            d = torch.cat([d, torch.from_numpy(self.gstats[self.setidx[sel]])], 1)
        return d, torch.from_numpy(t)"""
new = """        if self.stats:
            d = torch.cat([d, torch.from_numpy(self.gstats[self.setidx[sel]])], 1)
        ms = torch.from_numpy(self.msmooth[np.sort(sel)].astype(np.float32)) if self.msmooth is not None else None
        return d, torch.from_numpy(t), ms"""
assert old in s, "pool return"
s = s.replace(old, new)

old = """        if getattr(model, "descriptor_model", False):
            x, y = batcher.sample()"""
new = """        if getattr(model, "descriptor_model", False):
            x, y, ms = batcher.sample()"""
assert old in s, "train sample"
s = s.replace(old, new)

old = """        out = model(x) if getattr(model, "descriptor_model", False) else model(x, th)
        l = lossf(out, y)"""
new = """        out = model(x) if getattr(model, "descriptor_model", False) else model(x, th)
        l = lossf(out, y)
        if args.smooth_metal and ms is not None:
            # coarse-scale metalness target: asks for metalness to be constant over ~4 and ~8 px
            l = l + args.smooth_metal * (
                F.mse_loss(out[:, 2], ms[:, 0]) + F.mse_loss(out[:, 2], ms[:, 1])
            )"""
assert old in s, "train loss"
s = s.replace(old, new)

old = """    p.add_argument("--weighted", action="store_true", help="mix-aware per-set sampling weights")"""
new = """    p.add_argument("--weighted", action="store_true", help="mix-aware per-set sampling weights")
    p.add_argument("--smooth_metal", type=float, default=0.0,
                   help="weight of the coarse-scale metalness target term")"""
assert old in s, "argparse"
s = s.replace(old, new)
p.write_text(s)
print("patched train.py")
