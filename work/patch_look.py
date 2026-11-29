from pathlib import Path

p = Path("look.py")
s = p.read_text()
s = s.replace(
    "    ap.add_argument('--textures', nargs='+', required=True)",
    "    ap.add_argument('--textures', nargs='+', required=True)\n"
    "    ap.add_argument('--models', nargs='*', default=MODELS)\n"
    "    ap.add_argument('--diff', action='store_true', help='render |pred - GT| x3 instead of pred')",
)
s = s.replace(
    "        for n in MODELS:\n            y = INF.full_map(models[n], img, mode='circular').permute(1, 2, 0).numpy()\n            tiles.append(tile(y[..., a.channel], n, a.tile))",
    "        for n in a.models:\n"
    "            y = INF.full_map(models[n], img, mode='circular').permute(1, 2, 0).numpy()\n"
    "            if a.diff:\n"
    "                tiles.append(tile(np.abs(y[..., a.channel] - gt[..., a.channel]) * 3.0, f'|{n} - GT| x3', a.tile))\n"
    "            else:\n"
    "                tiles.append(tile(y[..., a.channel], n, a.tile))",
)
s = s.replace(
    "    models = {n: RUN.load_run((a.prefix + n) if a.prefix else None or n)[0] for n in MODELS}",
    "    models = {n: RUN.load_run((a.prefix + n) if a.prefix else n)[0] for n in MODELS}",
)
s = s.replace(
    "        cols = 4\n        rows = 2\n",
    "        cols = min(4, len(tiles))\n        rows = (len(tiles) + cols - 1) // cols\n",
)
s = s.replace(
    '        p = OUT / f"{stem}_{names[a.channel]}.png"',
    '        suffix = "_diff" if a.diff else ""\n        p = OUT / f"{stem}_{names[a.channel]}{suffix}.png"',
)
p.write_text(s)
print("patched look.py")
