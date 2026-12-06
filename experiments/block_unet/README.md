# Block U-Net experiments — not the shipping model

This folder holds the failed alternatives to the shipping model. Nothing here is used
by the shipping build, the serving path, or the evaluation that produced the shipping
numbers. The shipping model is the descriptor+gate network in `runs/r51_1b`
(`descrconvgate_stat9hint2st2`, 196,808 params, dev/hold 0.00518/0.00504), with
`runs/r43_ship` as the earlier checkpoint of the same family. Those live in `runs/`;
this folder is deliberately outside it.

## What was tried

Two families, both under 200k parameters, both trained on randomly sampled 256x256
regions with 16x16 output blocks:

1. **Block U-Net** — `BlockUNet` / `BlockUNetValid` (valid convolutions, cropped
   skip connections, depthwise-separable blocks, a 241-px receptive field derived
   from the operation sequence). The best arm is `block_steps25m` at 189,715
   params, dev/hold **0.03213 / 0.03166** over 25 M supervised pixels. It beats the
   old conv baseline (`msunet`, 0.0344/0.0340) and trails the descriptor model at
   the same 25 M budget (`descrnet`, 0.0172/0.0167) by 1.9x.
2. **Descriptor block** — `DescrBlock`, the fixed 672-d multi-octave descriptor +
   27 chroma + 192 thumbnail for each output pixel, a 128->64 trunk, a 9x9 local
   operator, two 3x3 convs over the 16x16 grid, and a thumbnail metalness gate
   (185,296 params). Best arm `descrblock_gate25m`: dev/hold **0.03695 / 0.03663**.
   Without the local operator and gate (`descrblock25m`, 171,251): 0.03762 / 0.03751.

Neither closes the gap to the descriptor network. The full reasoning, the ablations
(update count, input bands, statistics head, on-the-fly descriptor at the output,
the bottleneck and the input, chroma, local operator, gate, 512-px descriptor
context) and the failure log are in `REPORT.md` sections 8.35 and 8.36.

## Runs

`runs/<tag>/` here are the experiment runs (config, curve, log, checkpoint, summary):

| tag | what it is | dev/hold mean MSE |
|---|---|---|
| `block_steps25m` | best block U-Net (189,715) | 0.03213 / 0.03166 |
| `block_valid_steps` | block U-Net, 5 M px | 0.03381 / 0.03316 |
| `block_valid25m` | block U-Net, 80x80 output per 320 crop (976 updates) | 0.03665 / 0.03604 |
| `block_tg25m`, `block_tg100m`, `block_raw25m` | earlier same-padded / raw-head arms | 0.0368-0.0372 |
| `block_dt5m`, `block_dc5m`, `block_d891_5m`, `block_dmid5m`, `block_dmid_align5m` | descriptor branches on the block U-Net | 0.0283-0.0294 (5 M) |
| `descrblock_gate25m` | best descriptor block (185,296) | 0.03695 / 0.03663 |
| `descrblock25m` | descriptor block without local/gate (171,251) | 0.03762 / 0.03751 |
| `descrblock_local5m` | descriptor block, local operator, 5 M px | 0.02772 (monitor) |

The model classes stay registered in `work/pbrnet/models.py` (`BlockUNet`,
`BlockUNetValid`, `DescrBlock`) so these runs can still be loaded and inspected;
they are not part of the shipping model. The training and inspection scripts are in
`work/`: `tg_block.py` (trainer), `check_validunet.py` / `check_blockunet.py`
(geometry checks), `compare_block.py` (side-by-side renders), `canary_block.py`
(memorisation canary), `final_table.py` (this table's numbers).

`runs.load_run("<tag>")` only searches `runs/`, so the moved tags need the explicit
path:

```python
import json, torch, sys
from pathlib import Path
sys.path.insert(0, "work")
from pbrnet import runs as R

d = Path("experiments/block_unet/runs/block_steps25m")
m = R.build(json.loads((d / "config.json").read_text()))
m.load_state_dict(torch.load(d / "best.pt", map_location="cpu"))
```
