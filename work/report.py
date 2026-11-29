"""Assemble measured results into markdown tables.

Reads runs/<tag>/curve.json + summary.json + final_results.json + boundary_*.json.
"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RUNS = ROOT / "runs"


def curve(tag):
    p = RUNS / tag / "curve.json"
    return json.loads(p.read_text()) if p.exists() else []


def summary(tag):
    p = RUNS / tag / "summary.json"
    return json.loads(p.read_text()) if p.exists() else {}


def time_to(curve_, key, thresh):
    """First time (seconds) and pixels (count) at which key <= thresh (linear interp in time)."""
    prev = None
    for r in curve_:
        if r[key] <= thresh:
            if prev is None:
                return r["t"], r["px"]
            t0, v0 = prev["t"], prev[key]
            t1, v1 = r["t"], r[key]
            f = 0.0 if v1 == v0 else (v0 - thresh) / (v0 - v1)
            return t0 + f * (t1 - t0), prev["px"] + f * (r["px"] - prev["px"])
        prev = r
    return None, None


def main():
    tags = sys.argv[1:]
    fr = json.loads((RUNS / "final_results.json").read_text()) if (RUNS / "final_results.json").exists() else {}
    rows = []
    base = tags[0]
    bcur = curve(base)
    bthr = min((r["macro_mse_all"] for r in bcur), default=None)
    for tag in tags:
        c = curve(tag)
        s = summary(tag)
        f = fr.get(tag, {})
        hold = f.get("hold", {})
        t_thr, px_thr = time_to(c, "macro_mse_all", bthr) if bthr else (None, None)
        rows.append(
            dict(
                tag=tag,
                model=s.get("model"),
                params=s.get("n_params"),
                wall=s.get("wall"),
                px=s.get("budget"),
                steps=s.get("steps"),
                best=c and min(r["macro_mse_all"] for r in c),
                hold_mae=hold.get("mae"),
                hold_mse=hold.get("mse"),
                hold_macro_mae=hold.get("macro_mae"),
                hold_macro_mse=hold.get("macro_mse"),
                t_to_base=t_thr,
                px_to_base=px_thr,
            )
        )
    hdr = "| run | model | params | training wall (s) | px | steps | mon macro-MSE | hold MAE (r,a,m) | hold MSE (r,a,m) | hold macro-MSE | s to reach baseline mon macro-MSE | px to reach it |"
    print(hdr)
    print("|" + "---|" * 12)
    for r in rows:
        def fmt(v, n=4):
            return "–" if v is None else "/".join(f"{x:.{n}f}" for x in v)

        mac = "–" if not r["hold_macro_mse"] else f"{sum(r['hold_macro_mse'])/3:.5f}"
        t = "not reached" if r["t_to_base"] is None else f"{r['t_to_base']:.1f} s"
        px = "–" if r["px_to_base"] is None else f"{r['px_to_base']/1e6:.1f}M"
        print(
            f"| {r['tag']} | {r['model']} | {r['params']:,} | {r['wall']:.1f} | {r['px']/1e6:.1f}M | "
            f"{r['steps']} | {r['best']:.5f} | {fmt(r['hold_mae'])} | {fmt(r['hold_mse'],5)} | "
            f"{mac} | {t} | {px} |"
        )


if __name__ == "__main__":
    main()
