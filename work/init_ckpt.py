"""Add --init_ckpt so a finished run can be continued."""
from pathlib import Path

W = Path(__file__).parent
p = W / "train.py"
s = p.read_text()
old = '''    p.add_argument("--baseline_ckpt", default=None)'''
new = '''    p.add_argument("--baseline_ckpt", default=None)
    p.add_argument("--init_ckpt", default=None, help="warm-start the weights from this checkpoint")'''
assert s.count(old) == 1
s = s.replace(old, new)

old = '''    if args.stat_ckpt:'''
new = '''    if args.init_ckpt:
        import torch as _t

        ckp = Path(args.init_ckpt)
        ckp = ckp if ckp.is_absolute() else (ROOT / ckp)
        sd = _t.load(ckp)
        sd = sd["state_dict"] if isinstance(sd, dict) and "state_dict" in sd else sd
        model.load_state_dict(sd)
        print(f"  warm-started weights from {ckp}")
    if args.stat_ckpt:'''
assert s.count(old) == 1
s = s.replace(old, new)
p.write_text(s)
print("--init_ckpt added")
