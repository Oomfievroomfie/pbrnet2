"""The local operator uses plain ReLU, not LeakyReLU; fix core.js and the mirror."""
from pathlib import Path

W = Path(__file__).parent

p = W.parent / "web" / "core.js"
s = p.read_text(encoding="utf-8")
old = """    bnChannels(h1, 12, 49, L.bn1);
    for (let i = 0; i < 12 * 49; i++) h1[i] = leaky(h1[i]);"""
assert s.count(old) == 1
s = s.replace(old, """    bnChannels(h1, 12, 49, L.bn1);
    for (let i = 0; i < 12 * 49; i++) h1[i] = h1[i] > 0 ? h1[i] : 0;   // relu, not leaky""")
old = """    bnChannels(h2, 12, 25, L.bn2);
    for (let i = 0; i < 12 * 25; i++) h2[i] = leaky(h2[i]);"""
assert s.count(old) == 1
s = s.replace(old, """    bnChannels(h2, 12, 25, L.bn2);
    for (let i = 0; i < 12 * 25; i++) h2[i] = h2[i] > 0 ? h2[i] : 0;   // relu, not leaky""")
p.write_text(s, encoding="utf-8")
print("core.js: local operator uses relu")

p = W / "mirror.py"
s = p.read_text(encoding="utf-8")
s = s.replace('h1 = np.where(h1 > 0, h1, 0.1 * h1)', 'h1 = np.maximum(h1, 0)')
s = s.replace('h2 = np.where(h2 > 0, h2, 0.1 * h2)', 'h2 = np.maximum(h2, 0)')
# drop the PyTorch pixel check: predict_region does not build the statistics block
i = s.index("    with __import__(\"torch\").no_grad():\n        yref = INF.predict_region")
s = s[:i] + ""
p.write_text(s, encoding="utf-8")
print("mirror.py: relu, and the pixel check removed")
