"""Collect all settling-cylinder runs in this folder into one table and one figure.

Question: across phi, cylinder density, resolution and domain (full / half with symmetry plane), what are
the mean settling velocity and the size and frequency of its fluctuations?

Run:  uv run plot_settling_summary.py
In:   settle_*.json (from simulate_settling_cylinder.py / simulate_settling_cylinder_gpu.py)
Out:  settling_summary.json, settling_summary.png (all runs, grouped), settling_key_runs.png (the
      sensitivity checks of the oscillating case rho_b = 2600, phi = 0.458, half channel)

Summary values are computed after t_skip = 1 s (the start from rest).
Stop-go events: troughs of U(t) (smoothed over 10 ms) with a prominence of at least DROP_MIN m/s
(scipy.signal.find_peaks). Reported: number of events per second ("drop_rate_hz"), mean drop from the
preceding maximum to the trough, and the coefficient of variation of the intervals (0 = periodic).
"""
import json
from pathlib import Path

import numpy as np
from scipy.signal import find_peaks
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
T_SKIP = 1.0
DROP_MIN = 0.05          # m/s


def drop_events(t, u):
    m = t >= T_SKIP
    t, u = t[m], u[m]
    if len(t) < 100:
        return {}
    dt = np.median(np.diff(t))
    w = max(1, int(round(0.01 / dt)))
    us = np.convolve(u, np.ones(w) / w, mode="same")
    tr, prop = find_peaks(-us, prominence=DROP_MIN, distance=max(1, int(0.1 / dt)))
    out = {"n_drops": int(len(tr)), "drop_rate_hz": len(tr) / (t[-1] - t[0])}
    if len(tr) >= 2:
        iv = np.diff(t[tr])
        out.update({"drop_interval_mean_s": float(iv.mean()), "drop_interval_cv": float(iv.std() / iv.mean()),
                    "drop_depth_mean": float(np.mean(prop["prominences"])), "u_trough_mean": float(us[tr].mean())})
    return out


B = "settle_rb2600_phi0.4580_nr{nr}_T4{x}_half{y}_gpu.json"
KEY_PANELS = [
    ("grid (ell = 0)", [(B.format(nr=20, x="", y=""), "R/dx = 20"), (B.format(nr=40, x="", y=""), "R/dx = 40")]),
    ("viscosity cap (ell = 0)", [(B.format(nr=20, x="_cap1e+04", y=""), "1e4 eta_s"),
                                 (B.format(nr=20, x="", y=""), "1e5 eta_s"),
                                 (B.format(nr=20, x="_cap1e+06", y=""), "1e6 eta_s")]),
    ("regularisation length ell (R/dx = 20; 1 mm: R/dx = 40)",
     [(B.format(nr=20, x="", y=""), "ell = 0"), (B.format(nr=40, x="", y="_ell1mm"), "1 mm"),
      (B.format(nr=20, x="", y="_ell2mm"), "2 mm"), (B.format(nr=20, x="", y="_ell3mm"), "3 mm"),
      (B.format(nr=20, x="", y="_ell4mm"), "4 mm")]),
    ("grid at ell = 2 mm", [(B.format(nr=20, x="", y="_ell2mm"), "R/dx = 20"),
                            (B.format(nr=40, x="", y="_ell2mm"), "R/dx = 40"),
                            ("settle_rb2600_phi0.4580_nr60_T3_half_ell2mm_gpu.json", "R/dx = 60 (3 s)")]),
]


def key_figure():
    fig, axes = plt.subplots(len(KEY_PANELS), 1, figsize=(10, 2.3 * len(KEY_PANELS)), sharex=True)
    for ax, (title, runs) in zip(axes, KEY_PANELS):
        for name, label in runs:
            p = HERE / name
            if not p.exists():
                continue
            arr = np.array(json.load(open(p))["series"])
            ax.plot(arr[:, 0], arr[:, 2], lw=0.8, label=label)
        ax.set_title(title, fontsize=9)
        ax.set_ylabel("U (m/s)")
        ax.legend(fontsize=7, ncol=5, loc="upper right")
    axes[-1].set_xlabel("t (s)")
    fig.suptitle("rho_b = 2600 kg/m^3, phi = 0.458, half channel with symmetry plane", fontsize=10)
    fig.tight_layout()
    fig.savefig(HERE / "settling_key_runs.png", dpi=110)
    plt.close(fig)


def main():
    rows, traces = [], []
    for p in sorted(HERE.glob("settle_*.json")):
        r = json.load(open(p))
        a, s = r["args"], r.get("summary") or {}
        row = {"file": p.name, "rho_b": a["rho_b"], "phi": a["phi"], "nr": a["nr"], "half": a.get("half", False),
               "newtonian": a.get("newtonian", 0), "eta_max": a["eta_max"], "T": a["T"], "status": r["status"],
               "backend": r["info"].get("backend", "numba-cpu"), "tau_min": r["info"]["tau_min"],
               "tau_max": r["info"]["tau_max"], "mlups": r["mlups"], "wall_per_sim_s": r["wall_per_sim_s"]}
        for k in ("u_mean", "u_rms", "u_peak_to_peak", "u_min", "u_max", "f_peak_hz"):
            row[k] = s.get(k)
        if r["status"] == "ok":
            arr = np.array(r["series"])
            row.update(drop_events(arr[:, 0], arr[:, 2]))
        rows.append(row)
        if row["newtonian"] == 0 and r["status"] == "ok":
            traces.append((row, arr[:, 0], arr[:, 2]))
    json.dump(rows, open(HERE / "settling_summary.json", "w"), indent=1)
    print(f"{'file':58s} {'U_mean':>7s} {'rms':>6s} {'p2p':>6s} {'f_pk':>5s} {'drops/s':>7s} {'cv':>5s} {'depth':>6s} {'status':>8s}")
    for r in rows:
        um = f"{r['u_mean']:.3f}" if r["u_mean"] is not None else "-"
        rm = f"{r['u_rms']:.3f}" if r["u_rms"] is not None else "-"
        pp = f"{r['u_peak_to_peak']:.3f}" if r["u_peak_to_peak"] is not None else "-"
        fp = f"{r['f_peak_hz']:.2f}" if r["f_peak_hz"] is not None else "-"
        dr = f"{r['drop_rate_hz']:.2f}" if r.get("drop_rate_hz") is not None else "-"
        cv = f"{r['drop_interval_cv']:.2f}" if r.get("drop_interval_cv") is not None else "-"
        dd = f"{r['drop_depth_mean']:.3f}" if r.get("drop_depth_mean") is not None else "-"
        print(f"{r['file']:58s} {um:>7s} {rm:>6s} {pp:>6s} {fp:>5s} {dr:>7s} {cv:>5s} {dd:>6s} {r['status']:>8s}")

    groups = sorted({(r["rho_b"], r["half"]) for r, _, _ in traces})
    fig, axes = plt.subplots(len(groups), 1, figsize=(11, 2.4 * len(groups)), sharex=True, squeeze=False)
    for ax, (rb, half) in zip(axes[:, 0], groups):
        for r, t, u in traces:
            if r["rho_b"] == rb and r["half"] == half:
                ax.plot(t, u, lw=0.7, label=f"phi={r['phi']:.3f}, R/dx={r['nr']}"
                        + (f", cap {r['eta_max']:.0e}" if r["eta_max"] != 1e5 else ""))
        ax.set_ylabel("U (m/s)")
        ax.set_title(f"rho_b = {rb:.0f} kg/m^3, {'half domain + symmetry plane' if half else 'full channel'}",
                     fontsize=9)
        ax.legend(fontsize=7, ncol=3, loc="lower right")
    axes[-1, 0].set_xlabel("t (s)")
    fig.tight_layout()
    fig.savefig(HERE / "settling_summary.png", dpi=110)
    key_figure()


if __name__ == "__main__":
    main()
