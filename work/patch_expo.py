"""Photometric jitter: break the "bright highlight means metal" cue.

The worst false-metal textures are bright, high-contrast, non-metallic surfaces (painted wood,
paving stones, fur, leaves) where 17-25 % of the image is called metal. That is the model reading
*specularity/absolute brightness* as metalness. Global gain and gamma jitter on the sampled colour
makes absolute brightness uninformative, so the label has to be earned from chroma and structure.

Applied to the descriptor's RGB slots before the derived colour features are computed, so the two
stay consistent. No new parameters, no extra compute.
"""
from pathlib import Path

p = Path(__file__).parent / "train.py"
s = p.read_text()

old = """        self.colour = colour
        self.cumw = None"""
new = """        self.colour = colour
        self.cumw = None
        self.expo = cfg.get("expo", False)"""
assert old in s, "init"
s = s.replace(old, new)

old = """        # hint dropout
        hint[self.rng.random(n) < self.hint_p] = 0.5"""
new = """        # photometric jitter: global gain and gamma, applied identically to all channels
        if self.expo:
            g = self.rng.random(n) < 0.5
            if g.any():
                gain = self.rng.uniform(0.55, 1.5, size=(int(g.sum()), 1, 1)).astype(np.float32)
                rgb[g] = rgb[g] * gain
            g = self.rng.random(n) < 0.5
            if g.any():
                gam = self.rng.uniform(0.7, 1.45, size=(int(g.sum()), 1, 1)).astype(np.float32)
                rgb[g] = np.clip(rgb[g], 0.0, None) ** gam
        # hint dropout
        hint[self.rng.random(n) < self.hint_p] = 0.5"""
assert old in s, "augment"
s = s.replace(old, new)

old = """            colour=getattr(model, "needs_colour", False),
        )"""
new = """            colour=getattr(model, "needs_colour", False),
        ) if not args.expo else PoolBatcher(
            train_sets,
            args.bs_pixels,
            args.seed,
            cfg=dict(blur_p=0.5, tint_p=0.5, hint_p=0.5 if model.use_hint else 1.0,
                     dihedral=True, expo=True),
            stats=getattr(model, "needs_stats", False),
            colour=getattr(model, "needs_colour", False),
        )"""
assert old in s, "construct"
s = s.replace(old, new)

old = """    p.add_argument("--smooth_metal", type=float, default=0.0,"""
new = """    p.add_argument("--expo", action="store_true", help="global gain/gamma jitter (illumination)")
    p.add_argument("--smooth_metal", type=float, default=0.0,"""
assert old in s, "argparse"
s = s.replace(old, new)
p.write_text(s)
print("patched train.py with photometric jitter")
