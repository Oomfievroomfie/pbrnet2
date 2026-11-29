from pathlib import Path

p = Path(__file__).parent / "train.py"
s = p.read_text()

old = '    p.add_argument("--expo", action="store_true", help="global gain/gamma jitter (illumination)")'
new = (
    '    p.add_argument("--expo", action="store_true", help="global gain/gamma jitter (illumination)")\n'
    '    p.add_argument("--blur_p", type=float, default=0.5,\n'
    '                   help="probability of Gaussian-blurring the fine 9x9 patch augmentation")'
)
assert old in s, "argparse"
s = s.replace(old, new, 1)

n = s.count("cfg=dict(blur_p=0.5,")
assert n == 2, f"expected 2 cfg sites, found {n}"
s = s.replace("cfg=dict(blur_p=0.5,", "cfg=dict(blur_p=args.blur_p,")
p.write_text(s)
print("added --blur_p and threaded it into both batcher configs")
