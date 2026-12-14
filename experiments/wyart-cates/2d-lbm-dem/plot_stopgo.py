"""Analyse the wall-mode runs (runs/W_*.json from simulate_intruder.py --walls): stop-go cycles near the bottom?

Run:  uv run plot_stopgo.py [TAG ...]      (default: all runs/W_*.json)
Out:  stopgo_analysis.json (one row per run), fig_stopgo_<tag>.png (speed, gap, wall force, area fraction below
      the intruder, bridge), fig_stopgo_compare.png (speed against gap and gap against time, key runs)

Definitions (U = -v_y / (a/t0), lab frame; D = 2 R intruder diameter; U_bulk = mean U while gap > 2 D, after
the first fifth of that stretch; U_ref = median U while 2 D < gap < 4 D, the approach speed before the first
near-wall stop; in these short boxes the frictional runs already slow down well before 2 D, so U_bulk is
biased by the start-up and U_ref is the reference):
  stop        U (smoothed over 5 t0) falls below 0.1 U_ref, starting from a "go" phase in which it exceeded
              0.3 U_ref; the stop ends when U exceeds 0.3 U_ref again (hysteresis against noise).
  stop height gap at the start of a stop, in a and in D.
  final rest  the last stop, if U never recovers before the end of the run.
  dips        local minima of U (smoothed) with prominence > 0.3 U_ref while gap < 2 D (threshold-light view of
              the cycles: U_min / U_ref and the gap at each minimum; the last minimum before rest is excluded).
  bridge      a path of touching contacts (h < 0) joins the intruder and the bottom wall (recorded, but at
              phi = 0.78-0.80 it is almost always true, even with mu = 0: not a useful indicator).
  contacts below (from the frames, every --frame-every steps): touching pairs (h < 0) whose midpoint lies in
              the column |x - x_int| < 2 R between the bottom wall and the intruder centre; counted per unit
              column area (contacts per a^2) so that it does not shrink just because the gap does.
"""
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.signal import find_peaks
from scipy.spatial import cKDTree

HERE = Path(__file__).resolve().parent
RUNS = HERE / "runs"
LO, HI = 0.1, 0.3


def smooth(y, n):
    if n <= 1:
        return y
    k = np.ones(n) / n
    return np.convolve(np.pad(y, (n // 2, n - 1 - n // 2), mode="edge"), k, mode="valid")


def load(tag):
    d = json.loads((RUNS / f"{tag}.json").read_text())
    m, s = d["meta"], {k: np.asarray(v, dtype=float) for k, v in d["series"].items()}
    a, D, t0 = m["a"], 2 * m["r_int"], m["t0_steps"]
    t = s["t"] / t0
    U = -s["vy"] / m["v_scale"]
    dt = t[1] - t[0]
    Us = smooth(U, max(1, int(round(5 / dt))))
    gap = s["gap"]
    W = m["weight"]
    return dict(tag=tag, m=m, s=s, t=t, U=U, Us=Us, gap_a=gap / a, gap_D=gap / D, W=W, a=a, D=D)


def contacts_below(R):
    """Touching contacts per a^2 in the column |x - x_int| < 2R, y_lo < y < y_int, for every saved frame."""
    f = RUNS / f"{R['tag']}_frames.npz"
    if not f.exists():
        return None
    fr = np.load(f)
    lx, y_lo, r = float(fr["lx"]), float(fr["y_lo"]), fr["r"].astype(float)
    a, R0 = R["a"], r[0]
    out = []
    for x, y in zip(fr["x"].astype(float), fr["y"].astype(float)):
        pts = np.stack([np.mod(x, lx), y - y_lo + 1.0], 1)
        pr = cKDTree(pts, boxsize=[lx, 1e7]).query_pairs(2 * r.max(), output_type="ndarray")
        i, j = pr[:, 0], pr[:, 1]
        dx = x[j] - x[i]
        dx -= lx * np.round(dx / lx)
        dy = y[j] - y[i]
        touch = np.hypot(dx, dy) < r[i] + r[j]
        mx = x[i] + 0.5 * dx - x[0]
        mx -= lx * np.round(mx / lx)
        my = y[i] + 0.5 * dy
        sel = touch & (np.abs(mx) < 2 * R0) & (my < y[0]) & (i > 0)
        area = 4 * R0 * (y[0] - y_lo)
        out.append(sel.sum() / area * a * a)
    return fr["t"] / R["m"]["t0_steps"], np.array(out)


def analyse(R):
    t, Us, gD, ga = R["t"], R["Us"], R["gap_D"], R["gap_a"]
    s = R["s"]
    bulk = gD > 2
    ib = np.nonzero(bulk)[0]
    if len(ib) > 20:
        ib = ib[len(ib) // 5:]
        u_bulk = float(Us[ib].mean())
        u_bulk_std = float(R["U"][ib].std())
    else:
        u_bulk, u_bulk_std = float(np.abs(Us).max()), np.nan
    app = (gD > 2) & (gD < 4)
    u_ref = float(np.median(Us[app])) if app.sum() > 10 else u_bulk
    # stop detection with hysteresis
    stops = []
    state = "go" if Us[0] > HI * u_ref else "init"
    for k in range(len(t)):
        if state in ("go",) and Us[k] < LO * u_ref:
            stops.append(dict(k0=k))
            state = "stop"
        elif state == "stop" and Us[k] > HI * u_ref:
            stops[-1]["k1"] = k
            state = "go"
        elif state == "init" and Us[k] > HI * u_ref:
            state = "go"
    rows = []
    for i, st in enumerate(stops):
        k0, k1 = st["k0"], st.get("k1")
        nxt = stops[i + 1]["k0"] if i + 1 < len(stops) else len(t)
        row = dict(t_start=float(t[k0]), gap_a=float(ga[k0]), gap_D=float(gD[k0]),
                   final=k1 is None,
                   duration=float(t[k1] - t[k0]) if k1 is not None else float(t[-1] - t[k0]),
                   bridge_frac_during=float(s["bridge"][k0:(k1 or len(t))].mean()),
                   f_wall_strip_max=float(s["f_wall_strip"][k0:(k1 or len(t))].max() / R["W"]),
                   phi_below_start=float(s["phi_below"][k0]) if np.isfinite(s["phi_below"][k0]) else None)
        if k1 is not None:
            seg = slice(k1, nxt)
            row["u_peak_after"] = float(Us[seg].max())
            row["u_peak_after_rel"] = float(Us[seg].max() / u_ref)
            row["travel_until_next_a"] = float(ga[k1] - ga[min(nxt, len(t) - 1)])
            row["go_duration"] = float(t[min(nxt, len(t) - 1)] - t[k1])
        rows.append(row)
    pk, _ = find_peaks(-Us, prominence=0.3 * u_ref)
    dips = [dict(t=float(t[k]), gap_a=float(ga[k]), u_min_rel=float(Us[k] / u_ref),
                 f_wall_strip=float(s["f_wall_strip"][k] / R["W"])) for k in pk if gD[k] < 2]
    near = [r for r in rows if r["gap_D"] < 2]
    bulk_stops = [r for r in rows if r["gap_D"] >= 2]
    out = dict(tag=R["tag"], phi=R["m"]["phi"], mu=R["m"]["mu"], load=R["m"]["load"], rho=R["m"]["rho"],
               shrink=R["m"].get("shrink"), lub_mult=R["m"].get("lub_mult", 1.0), tau=R["m"]["tau"],
               t_end=float(t[-1]), gap_end_a=float(ga[-1]), u_end=float(Us[-1]),
               u_bulk=u_bulk, u_bulk_std_rel=u_bulk_std / u_bulk if u_bulk else None, u_ref=u_ref,
               n_stops_bulk=len(bulk_stops), n_stops_near_bottom=len(near),
               n_cycles_near_bottom=sum(1 for r in near if not r["final"]),
               first_stop_near_bottom=near[0] if near else None, stops=rows, dips=dips,
               reached_rest=bool(rows and rows[-1]["final"]),
               max_overlap=float(np.nanmax(s["max_overlap"])), max_overlap_wall=float(np.nanmax(s["max_overlap_wall"])),
               mach_fluid_max=float(np.nanmax(s["u_max_fluid"])) * np.sqrt(3),
               drho_max=float(np.nanmax(s["drho_max"])),
               fluid_mass_drift=R["m"].get("fluid_mass_drift"))
    return out


def fig_run(R, A):
    t, s = R["t"], R["s"]
    fig, axs = plt.subplots(4, 1, figsize=(9, 9), sharex=True)
    ax = axs[0]
    ax.plot(t, R["U"], lw=0.4, color="0.6", label="U")
    ax.plot(t, R["Us"], lw=1.0, color="C0", label="U (5 t0 average)")
    ax.axhline(A["u_ref"], color="k", ls=":", lw=0.8, label="U_ref (2D < gap < 4D)")
    ax.axhline(0, color="k", lw=0.5)
    for st in A["stops"]:
        ax.axvline(st["t_start"], color="C3", lw=0.6, alpha=0.6)
    ax.set_ylabel("U / (a/t0)")
    ax.legend(fontsize=7, loc="upper right")
    ax = axs[1]
    ax.plot(t, R["gap_a"], color="C1")
    ax.set_ylabel("gap to bottom / a")
    ax.set_yscale("log")
    ax = axs[2]
    W = R["W"]
    ax.plot(t, s["f_wall_strip"] / W, lw=0.6, label="bottom wall, |x - x_int| < 2R")
    ax.plot(t, (s["f_wall_bot"] + s["f_wall_top"]) / W, lw=0.6, label="bottom + top wall (net)")
    ax.plot(t, s["f_wall_int"] / W, lw=0.6, label="bottom wall on intruder")
    ax.set_ylabel("DEM wall force / W")
    ax.legend(fontsize=7, loc="upper left")
    ax = axs[3]
    ax.plot(t, s["phi_below"], lw=0.6, color="C2", label="area fraction below intruder")
    ax.set_ylabel("phi below (green)")
    cb = R.get("cb")
    if cb is not None:
        ax2 = ax.twinx()
        ax2.plot(cb[0], cb[1], color="C3", lw=0.9)
        ax2.set_ylabel("touching contacts below / a^2 (red)", color="C3", fontsize=8)
    ax.set_xlabel("t / t0")
    m = R["m"]
    fig.suptitle(f"{R['tag']}: phi = {m['phi']}, mu = {m['mu']:g}, S = {m['load']:g}, rho = {m['rho']:g}; "
                 f"{A['n_stops_near_bottom']} stops with gap < 2D ({A['n_cycles_near_bottom']} with restart)",
                 fontsize=9)
    fig.tight_layout()
    fig.savefig(HERE / f"fig_stopgo_{R['tag']}.png", dpi=110)
    plt.close(fig)


KEY = ["W_p80_mu0_S10", "W_p80_mu0_S3", "W_p78_mu0_S3", "W_p80_mu1_S10", "W_p80_mu1_S10_seed2",
       "W_p80_mu1_S10_rho10", "W_p80_mu1_S3", "W_p78_mu1_S3"]


def fig_compare(runs, ana):
    """Key runs: mu = 0 dashed, mu = 1 solid. (a) speed against gap, (b) gap against time near the bottom."""
    fig, axs = plt.subplots(1, 2, figsize=(12, 4.8))
    for R, A in zip(runs, ana):
        if R["tag"] not in KEY:
            continue
        ls = "--" if R["m"]["mu"] == 0 else "-"
        near = R["gap_D"] < 2.5
        line, = axs[0].plot(R["gap_a"][near], R["Us"][near] / A["u_ref"], ls=ls, lw=0.9, label=R["tag"][2:])
        k0 = np.argmax(near)
        axs[1].plot(R["t"][k0:] - R["t"][k0], R["gap_a"][k0:], ls=ls, lw=0.9, color=line.get_color())
    axs[0].set_xlim(40, -1)
    axs[0].axhline(0, color="k", lw=0.5)
    axs[0].set_xlabel("gap to bottom / a  (time runs to the right; D = 16 a)")
    axs[0].set_ylabel("U / U_ref  (5 t0 average)")
    axs[0].legend(fontsize=7, title="dashed: mu = 0, solid: mu = 1", title_fontsize=7)
    axs[1].set_xlabel("t / t0 since gap < 2.5 D")
    axs[1].set_ylabel("gap / a")
    axs[1].set_xlim(0, 2500)
    for ax in axs:
        ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(HERE / "fig_stopgo_compare.png", dpi=110)
    plt.close(fig)


def main():
    tags = sys.argv[1:] or sorted(p.stem for p in RUNS.glob("W_*.json"))
    runs = [load(t) for t in tags]
    ana = [analyse(R) for R in runs]
    for R, A in zip(runs, ana):
        R["cb"] = contacts_below(R)
        if R["cb"] is not None:
            tc, nc = R["cb"]
            A["contacts_below_bulk"] = float(nc[np.interp(tc, R["t"], R["gap_D"]) > 2].mean())
            for st in A["stops"]:      # contacts below at the frame closest to the start of each stop
                st["contacts_below"] = float(nc[np.argmin(np.abs(tc - st["t_start"]))])
    for R, A in zip(runs, ana):
        fig_run(R, A)
        f = A["first_stop_near_bottom"]
        print(f"{A['tag']:28s} U_bulk={A['u_bulk']:.3f} U_ref={A['u_ref']:.3f} stops: bulk {A['n_stops_bulk']},"
              f" near bottom {A['n_stops_near_bottom']} (restarts {A['n_cycles_near_bottom']}); "
              + (f"first near-bottom stop at gap {f['gap_a']:.1f} a = {f['gap_D']:.2f} D, t={f['t_start']:.0f}; " if f else "")
              + f"end gap {A['gap_end_a']:.2f} a, U_end {A['u_end']:.4f}, rest={A['reached_rest']}")
        print("    dips (gap a, U_min/U_ref): " + ", ".join(f"({d['gap_a']:.1f}, {d['u_min_rel']:.2f})" for d in A["dips"]))
        for st in A["stops"]:
            if st["gap_D"] < 2:
                print(f"    stop t={st['t_start']:7.0f} gap={st['gap_a']:6.2f} a dur={st['duration']:6.0f} t0 "
                      f"bridge={st['bridge_frac_during']:.2f} Fstrip={st['f_wall_strip_max']:.2f} W "
                      f"peak_after={st.get('u_peak_after_rel', float('nan')):.2f} U_ref final={st['final']}")
    fig_compare(runs, ana)
    (HERE / "stopgo_analysis.json").write_text(json.dumps(ana, indent=1))
    print("wrote stopgo_analysis.json, fig_stopgo_*.png")


if __name__ == "__main__":
    main()
