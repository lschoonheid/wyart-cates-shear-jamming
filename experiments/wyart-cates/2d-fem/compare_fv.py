"""Compare the finite-element (FEM) settling runs with the finite-volume (FV) runs of ../2d-fv/.

Run:  uv run compare_fv.py [runs/<name>.json ...]        (default: all runs/phi*_mu*.json)
Out:  compare_fv.png (U(t) of FEM and FV, one panel per case), compare_fv.json (the statistics); prints a Markdown table

For each FEM run with packing fraction phi and mass mu, the FV run is ../2d-fv/runs/sweep_phi<phi>_mu<mu>.json (h = 2.5 mm),
and, if it exists, the FV grid check ../2d-fv/runs/grid_h1.25_phi<phi>_mu<mu>.json (h = 1.25 mm).
Statistics over the second half of each run: mean U, peak-to-peak, frequency from the mean crossings (oscillation_stats).
"""
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from plot_settling import oscillation_stats

HERE = Path(__file__).resolve().parent
FV = HERE.parent / "2d-fv" / "runs"


def load(path):
    r = json.loads(Path(path).read_text())
    return np.asarray(r["t"]), np.asarray(r["U"]), r


def main():
    files = [Path(a) for a in sys.argv[1:]] or sorted((HERE / "runs").glob("phi*_mu*.json"))
    rows = []
    fig, axes = plt.subplots(len(files), 1, figsize=(10, 2.6 * len(files)), squeeze=False)
    for ax, fpath in zip(axes[:, 0], files):
        t, U, r = load(fpath)
        p = r["params"]
        tag = f"phi{p['phi']:.3f}_mu{p['mu']:g}"
        row = {"case": fpath.stem, "phi": p["phi"], "mu": p["mu"], "fem_t_end": float(t[-1]),
               "fem": oscillation_stats(t, U), "fem_wall_s_per_s": r["wall_s"] / t[-1]}
        ax.plot(t, U, lw=1, label=f"FEM ({r['elements']} P2 triangles)", color="tab:blue")
        for kind, name in (("fv_h2.5", f"sweep_{tag}.json"), ("fv_h1.25", f"grid_h1.25_{tag}.json")):
            fv = FV / name
            if fv.exists():
                tf, Uf, rf = load(fv)
                row[kind] = oscillation_stats(tf, Uf)
                row[kind + "_t_end"] = float(tf[-1])
                ax.plot(tf, Uf, lw=0.9, alpha=0.8, label=f"FV h = {rf['params']['h']*1e3:g} mm",
                        color="tab:orange" if kind == "fv_h2.5" else "tab:green")
        ax.set(ylabel="U (m/s)", title=f"phi = {p['phi']}, mu = {p['mu']*1e3:.0f} g", xlim=(0, None))
        ax.legend(fontsize=8, loc="lower right")
        rows.append(row)
    axes[-1, 0].set_xlabel("t (s)")
    fig.tight_layout()
    fig.savefig(HERE / "compare_fv.png", dpi=100)
    (HERE / "compare_fv.json").write_text(json.dumps(rows, indent=1) + "\n")

    def fmt(s):
        return f"{s['mean']:.3f} | {s['p2p']:.4f} | {s['freq']:.1f}" if s else "- | - | -"

    print("| phi | mu (g) | FEM mean U | FEM p2p | FEM f (Hz) | FV2.5 mean U | FV2.5 p2p | FV2.5 f (Hz) | FV1.25 mean U | FV1.25 p2p | FV1.25 f (Hz) |")
    print("|---|---|---|---|---|---|---|---|---|---|---|")
    for row in rows:
        print(f"| {row['phi']:.3f} | {row['mu']*1e3:.0f} | {fmt(row['fem'])} | {fmt(row.get('fv_h2.5'))} | {fmt(row.get('fv_h1.25'))} |")
    print("wrote", HERE / "compare_fv.png")


if __name__ == "__main__":
    main()
