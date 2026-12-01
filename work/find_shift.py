"""Which shift does torch's gate actually apply? Solve for it from the dumped g2out and gate."""
import numpy as np

z = np.load("look/newtest/poc_data.npz")
g2 = z["g2out"].astype(np.float64)
gate = z["gate"].astype(np.float64)
print(f"g2out: mean {g2.mean():+.4f}  median {np.median(g2):+.4f}")
print(f"torch gate: mean {gate.mean():.4f}  median {np.median(gate):.4f}")
for s in (-0.5, -0.75, -1.0, -1.25, -1.5):
    print(f"  sigmoid(g2out {s:+.2f}) mean {np.mean(1 / (1 + np.exp(-(g2 + s)))):.4f}   "
          f"median {np.median(1 / (1 + np.exp(-(g2 + s)))):.4f}")
# exact: invert the sigmoid per sample and take the median offset
off = np.log(gate / (1 - gate)) - g2
print(f"implied shift per sample: median {np.median(off):+.4f}  mean {off.mean():+.4f}  "
      f"std {off.std():.4f}")
