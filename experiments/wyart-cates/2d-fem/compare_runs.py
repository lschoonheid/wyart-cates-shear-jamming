"""Compare FEM settling runs with each other (mesh, time step, viscosity cap, nonlocal length) on a common time window.

Run:  uv run compare_runs.py --out <name> [--window 1 2] runs/<a>.json runs/<b>.json ...
Out:  <name>.png (U(t) of all runs), <name>.json (statistics); prints a Markdown table

Statistics over the window (default: the second half of the shortest run): mean U, peak-to-peak, frequency from the mean
crossings (oscillation_stats), and the mean volume of the jammed region (eta at the cap, i.e. f >= f_cap) over the snapshots
of f in the window: the sum over the triangles of (fraction of jammed vertices) x (volume of revolution 2 pi r A).
"""
import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from plot_settling import oscillation_stats

HERE = Path(__file__).resolve().parent


def jammed_volume(npz, p, t0, t1):
    """Mean volume (cm^3) with eta at the cap over the snapshots in [t0, t1]."""
    z = np.load(npz)
    x_cap = 1 - p["eta_max_ratio"] ** -0.5
    f_cap = (p["phi"] / x_cap - p["phi_0"]) / (p["phi_m"] - p["phi_0"])   # phi / phi_J(f) = x_cap
    pts, tri = z["p"], z["tri"]
    nv = pts.shape[1]
    P = pts[:, tri]
    area = 0.5 * np.abs((P[0, 1] - P[0, 0]) * (P[1, 2] - P[1, 0]) - (P[0, 2] - P[0, 0]) * (P[1, 1] - P[1, 0]))
    vol = 2 * np.pi * P[0].mean(axis=0) * area
    sel = (z["t"] >= t0) & (z["t"] <= t1)
    if not sel.any():
        return float("nan")
    v = [(vol * (f[:nv][tri] >= f_cap - 1e-9).mean(axis=0)).sum() for f in z["f"][sel]]
    return float(np.mean(v) * 1e6)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("files", nargs="+")
    ap.add_argument("--window", type=float, nargs=2, default=None)
    ap.add_argument("--out", default="compare_runs")
    a = ap.parse_args()
    runs = [(Path(f), json.loads(Path(f).read_text())) for f in a.files]
    t_end = min(r["t"][-1] for _, r in runs)
    t0, t1 = a.window if a.window else (0.5 * t_end, t_end)
    fig, ax = plt.subplots(figsize=(10, 4))
    rows = []
    for path, r in runs:
        t, U = np.asarray(r["t"]), np.asarray(r["U"])
        m = (t >= t0) & (t <= t1)
        st = oscillation_stats(t[m] - t0, U[m], start=0.0)
        p = r["params"]
        row = {"run": path.stem, "elements": r["elements"], "h_mm": [p["h_ball"] * 1e3, p["h_near"] * 1e3, p["h_far"] * 1e3],
               "dt_max": p["dt_max"], "eta_cap": p["eta_max_ratio"], "ell_mm": p.get("ell", 0) * 1e3, "window": [t0, t1],
               **st, "jammed_cm3": jammed_volume(path.with_suffix(".npz"), p, t0, t1),
               "wall_s_per_s": r["wall_s"] / t[-1]}
        rows.append(row)
        ax.plot(t, U, lw=0.9, label=f"{path.stem} ({r['elements']} el.)")
    ax.axvspan(t0, t1, color="0.9", zorder=-1)
    ax.set(xlabel="t (s)", ylabel="U (m/s)", xlim=(0, None))
    ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(HERE / f"{a.out}.png", dpi=100)
    (HERE / f"{a.out}.json").write_text(json.dumps(rows, indent=1) + "\n")
    print(f"window {t0:.2f}-{t1:.2f} s")
    print("| run | elements | h ball/near/far (mm) | dt max | cap | ell (mm) | mean U | p2p | freq (Hz) | cycles | jammed vol (cm^3) | wall s per s |")
    print("|---|---|---|---|---|---|---|---|---|---|---|---|")
    for w in rows:
        print(f"| {w['run']} | {w['elements']} | {'/'.join(f'{h:g}' for h in w['h_mm'])} | {w['dt_max']:g} | {w['eta_cap']:g} | "
              f"{w['ell_mm']:g} | {w['mean']:.3f} | {w['p2p']:.3f} | {w['freq']:.1f} | {w['n_cycles']} | {w['jammed_cm3']:.3f} | "
              f"{w['wall_s_per_s']:.0f} |")


if __name__ == "__main__":
    main()
