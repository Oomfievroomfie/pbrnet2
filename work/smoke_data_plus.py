"""Smoke test for a derived data root before any training spends time on it.

The failure this exists for: `--data data_plus` loaded the trainer's own pool but `pbrnet.data` still resolved
its root to `data/`, so the 8 new sets were filtered out of the sampler and the two comparison arms were
bit-identical - a "comparison" between a run and itself. And the monitor eval then died on a cache path that
only existed in the other root. Both are cheap to assert.

Run: python work/smoke_data_plus.py [data_plus]
"""
import json
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "work"))
import tg_train as T  # noqa: E402
from pbrnet import data as DT  # noqa: E402
from pbrnet import evaluate as EV  # noqa: E402
from pbrnet import models as M  # noqa: E402

root = sys.argv[1] if len(sys.argv) > 1 else "data_plus"
T.DATA = T.ROOT / root
T.POOL = T.DATA / "baseline_pool"
T.DT.DATA = T.DATA
base = json.loads((ROOT / "data" / "sets.json").read_text())
sets = DT.load_sets()
meta = json.loads((T.POOL / "meta.json").read_text())
print(f"root {root}: {len(sets)} sets in sets.json, {len(meta)} in pool meta, "
      f"base has {len(base)}")

ok = True


def check(name, cond, detail=""):
    global ok
    ok = ok and bool(cond)
    print(f"  {'PASS' if cond else 'FAIL'}  {name}{('  ' + detail) if detail else ''}")


check("sets.json and pool meta agree", len(sets) == len(meta), f"{len(sets)} vs {len(meta)}")
check("new sets are appended, base order preserved",
      [e["set"] for e in sets[: len(base)]] == [e["set"] for e in base])

# every cache path resolves, for old and new sets alike
bad = []
for e in sets:
    p = (DT.DATA / e["cache"])
    if not p.exists():
        bad.append((e["set"], str(p)))
check("every set's cache resolves", not bad, f"{len(bad)} missing, e.g. {bad[:2]}")

# pool rows for the split, and per-set statistics tables
d = T.GPUData("train", True, True, True)
print(f"  pool: {len(d.idx)} rows, {int(d.setidx.max()) + 1} sets, "
      f"gstats {len(d.gstats.numpy())}, scales {len(d.stats_scales.numpy())}")
check("pool rows == meta rows", len(d.idx) == sum(m["count"] for m in meta))
check("set index count matches", int(d.setidx.max()) + 1 == len(sets))
check("gstats rows match set count", len(d.gstats.numpy()) == len(sets))
check("stats_scales rows match set count", len(d.stats_scales.numpy()) == len(sets))

# the new sets must actually be drawable, and their batch must build
nold = len(base)
new_rows = np.where(d.setidx >= nold)[0]
check("new set rows exist in the pool", len(new_rows) > 0, f"{len(new_rows)} rows")
rng = np.random.default_rng(0)
sel = np.sort(rng.choice(new_rows, size=8, replace=False))
perms = [(p[:, None] * 3 + np.arange(3)[None, :]).reshape(-1).astype(np.int32)
         for _, p in T.D.permutations()]
k, tint, gain, gmask, gam, hmask = d.picks(8, rng, perms, 0.5, 0.5, True)
x, y, gt = T.build_batch(d, T.Tensor(sel.astype(np.int32)), 0, T.Tensor(tint), T.Tensor(gain),
                         T.Tensor(gmask), T.Tensor(gam), T.Tensor(hmask),
                         [T.Tensor(perms[k])], d.zero_idx, 8)
check("a batch of the new sets builds", x.shape == (8, 753), f"{tuple(x.shape)}")

# evaluation path, tiny spec, in this root
sd = {k: v.numpy() for k, v in M.build("descrconvgate_stat9hint2st2").state_dict().items()}
model = T.GPUModel(sd) if hasattr(T, "GPUModel") else None
m = M.build("descrconvgate_stat9hint2st2")
m.eval()
spec = dict(which="all", nsets=3, crops=1, size=32, npx=64, seed=11)
pts = EV._points(spec, DT.make_splits())
res = EV.evaluate(m, spec, DT.make_splits(), points=pts)
check("evaluate runs on the new root", res["n"] == 3 * 64, f"n={res['n']}")

# how much exposure the new sets get in a real draw
draws = np.concatenate([d.draw(32768, rng) for _ in range(8)])
share = float((d.setidx[draws] >= nold).mean())
print(f"  new-set share of a weighted draw: {share * 100:.2f}%  (they are {len(sets) - nold} of "
      f"{len(sets)} sets)")
total_rows_new = float((d.setidx >= nold).mean())
print(f"  new-set share of the pool:        {total_rows_new * 100:.2f}%")
print("PASS: data root wired through" if ok else "FAIL: see above")
sys.exit(0 if ok else 1)
