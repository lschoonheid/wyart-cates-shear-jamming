"""Analyse and plot the intruder runs: steady speed, fluctuations, spectra, contact fractions.

Question: is the intruder speed steady, noisy, or oscillating? Does it depend on friction (mu = 1 vs 0)?

Run:  uv run plot_intruder.py
In:   runs/*.json (from simulate_intruder.py), validate_single_disk.json, estimate_jamming.json
Out:  analysis.json (one row per run), fig_*.png, next to this script

Steady window: the last half of each run (after the start-up transient).
Per run: mean speed U = -<v_y> (relative to the mean fluid velocity), its standard deviation, the 5-95 %
spread relative to U, the dominant frequency of the spectrum of the detrended v_y (Welch), the period and
height of the first autocorrelation maximum (height > ~0.5: periodic; small: broadband noise), and the
fraction of frictional contacts (h < 0) among the near pairs (h < 0.1 a) in a ring around the intruder.
Regime checks per run: intruder Mach number (max |v| / c_s), intruder Reynolds number U 2R / nu, disk
Stokes number a U / nu (= rho_p a^2 gammadot / eta with gammadot ~ U / a, an upper bound), and, for newer
runs, the max fluid speed (Mach) and max |rho - 1| (compressibility).
Time in units of t0 = eta a / F_R, speed in a / t0, stress in sigma* = F_R / a.
"""
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from scipy.ndimage import uniform_filter1d  # noqa: E402
from scipy.signal import detrend, find_peaks, welch  # noqa: E402

HERE = Path(__file__).resolve().parent
RUNS = HERE / "runs"


def load(tag):
    d = json.loads((RUNS / f"{tag}.json").read_text())
    s = {k: np.asarray(v) for k, v in d["series"].items()}
    return d["meta"], s


def acf_period(v, dt):
    """Autocorrelation of v: lag and height of its first maximum after the first zero crossing.
    A height > ~0.5 means a periodic signal; broadband (red) noise gives a small or no second maximum."""
    v = v - v.mean()
    n = len(v)
    c = np.correlate(v, v, "full")[n - 1:] / (v.var() * np.arange(n, 0, -1))
    c = c[: n // 2]
    z = np.argmax(c < 0)
    if z == 0:
        return None, 0.0
    j = z + int(np.argmax(c[z:]))
    return float(j * dt), float(c[j])


def cycles(t, v, smooth_t0=10.0, prominence=0.3):
    """Speed peaks of the smoothed signal with prominence > `prominence` * mean: number, mean period,
    coefficient of variation of the period (small = regular oscillation), mean peak-to-trough / mean."""
    dt = float(np.median(np.diff(t)))
    vs = uniform_filter1d(v, max(1, int(smooth_t0 / dt)))
    m = vs.mean()
    pk, _ = find_peaks(vs, prominence=prominence * m)
    tr, _ = find_peaks(-vs, prominence=prominence * m)
    out = dict(n_peaks=int(len(pk)), period=None, period_cv=None, p2p_rel=None)
    if len(pk) >= 3:
        per = np.diff(t[pk])
        out.update(period=float(per.mean()), period_cv=float(per.std() / per.mean()))
    if len(pk) and len(tr):
        out["p2p_rel"] = float((vs[pk].mean() - vs[tr].mean()) / m)
    return out


def analyse(tag, frac=0.5):
    meta, s = load(tag)
    t0 = meta["t0_steps"]
    vs = meta["v_scale"]
    t = s["t"] / t0
    v = -(s["vy"] - s["u_fluid"]) / vs
    w = t > t[-1] * (1 - frac)
    vw = v[w]
    tw = t[w]
    row = dict(tag=tag, phi=meta["phi"], mu=meta["mu"], load=meta["load"], rho=meta["rho"],
               t_end=float(t[-1]), steps=int(meta["steps_done"]), steps_per_s=meta["steps_per_s"],
               mlups=meta["mlups"], n_disks=meta["n_disks"])
    if len(vw) < 16:
        return row
    u = float(vw.mean())
    dt = float(np.median(np.diff(tw)))
    vd = detrend(vw)
    f, p = welch(vd, fs=1 / dt, nperseg=min(len(vw), 1024))
    k = 2 + int(np.argmax(p[2:]))
    period, acf_peak = acf_period(vd, dt)
    ring = s["n_contact_ring"][w].sum() / max(s["n_near_ring"][w].sum(), 1)
    allc = s["n_contact_all"][w].sum() / max(s["n_near_all"][w].sum(), 1)
    nu = meta["eta"]
    u_lat = u * vs
    regime = dict(
        mach_int=float(np.abs(s["vy"]).max() * np.sqrt(3)),
        reynolds_int=float(u_lat * 2 * meta["r_int"] / nu),
        stokes_disk=float(meta["a"] * u_lat / nu),     # rho_p a^2 gammadot / eta with gammadot ~ U / a (upper bound)
    )
    if "u_max_fluid" in s:
        regime.update(mach_fluid_max=float(s["u_max_fluid"].max() * np.sqrt(3)), drho_max=float(s["drho_max"].max()),
                      mach_fluid_mean=float(s["u_max_fluid"][w].mean() * np.sqrt(3)))
    row.update(regime)
    row.update(cycles(tw, vw))
    row.update(U=u, U_std=float(vw.std()), spread_rel=float((np.percentile(vw, 95) - np.percentile(vw, 5)) / abs(u))
               if u != 0 else None, f_peak=float(f[k]), acf_period=period, acf_peak=acf_peak,
               frac_contact_ring=float(ring), frac_contact_all=float(allc),
               z_int=float(s["z_int"][w].mean()), fn_ring=float(s["fn_mean_ring"][w].mean()),
               max_overlap=float(s["max_overlap"][w].max()), dist_a=float((s["y"][0] - s["y"][-1]) / meta["a"]),
               f_contact_share=float((s["f_contact_n"][w] + s["f_contact_t"][w] + s["f_rep"][w]).mean()
                                     / meta["weight"]),
               f_lub_share=float(s["f_lub"][w].mean() / meta["weight"]),
               f_hydro_share=float(s["f_hydro"][w].mean() / meta["weight"]))
    return row


def fig_series(tags, name, labels=None, title=""):
    if not tags:
        return
    fig, axes = plt.subplots(2, 1, figsize=(9, 6), sharex=True)
    for i, tag in enumerate(tags):
        meta, s = load(tag)
        t = s["t"] / meta["t0_steps"]
        v = -(s["vy"] - s["u_fluid"]) / meta["v_scale"]
        lab = labels[i] if labels else tag
        axes[0].plot(t, v, lw=0.7, label=lab)
        fr = s["n_contact_ring"] / np.maximum(s["n_near_ring"], 1)
        axes[1].plot(t, fr, lw=0.7)
    axes[0].set_ylabel("intruder speed  U / (a/t0)")
    axes[0].legend(fontsize=7)
    axes[0].set_title(title)
    axes[1].set_ylabel("contact fraction (h<0) near intruder\n(frictional if mu>0)")
    axes[1].set_xlabel("time  t / t0")
    fig.tight_layout()
    fig.savefig(HERE / name, dpi=120)
    plt.close(fig)


def fig_snapshot(tag, name):
    meta, s = load(tag)
    d = np.load(RUNS / f"{tag}_final.npz")
    x, y, r = d["x"], d["y"], d["r"]
    lx, ly = float(d["lx"]), float(d["ly"])
    start, pj = d["start"], d["pj"]
    fig, ax = plt.subplots(figsize=(5, 5 * ly / lx))
    for i in range(len(r)):
        c = "0.35" if i == 0 else ("#9ecae1" if r[i] < 1.2 * meta["a"] else "#c6dbef")
        ax.add_patch(plt.Circle((x[i], y[i]), r[i], color=c, lw=0))
    ii = np.repeat(np.arange(len(r)), np.diff(start))
    for i, j in zip(ii, pj):
        dx = x[j] - x[i]
        dx -= lx * np.round(dx / lx)
        dy = y[j] - y[i]
        dy -= ly * np.round(dy / ly)
        h = np.hypot(dx, dy) - r[i] - r[j]
        if h < 0:
            ax.plot([x[i], x[i] + dx], [y[i], y[i] + dy], color="#d62728", lw=0.8)
    ax.set_xlim(0, lx)
    ax.set_ylim(0, ly)
    ax.set_aspect("equal")
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_title(f"{tag}: contacts (h<0) in red", fontsize=8)
    fig.tight_layout()
    fig.savefig(HERE / name, dpi=110)
    plt.close(fig)


def fig_spectra(tags, name, labels=None):
    """Spectrum of the detrended intruder speed (last half of each run), relative to the mean speed."""
    fig, ax = plt.subplots(figsize=(7, 4))
    for i, tag in enumerate(tags):
        if not (RUNS / f"{tag}.json").exists():
            continue
        meta, s = load(tag)
        t = s["t"] / meta["t0_steps"]
        v = -(s["vy"] - s["u_fluid"]) / meta["v_scale"]
        w = t > t[-1] / 2
        vd = detrend(v[w]) / v[w].mean()
        dt = float(np.median(np.diff(t[w])))
        f, p = welch(vd, fs=1 / dt, nperseg=min(len(vd), 2048))
        ax.loglog(f[1:], p[1:], lw=0.9, label=labels[i] if labels else tag)
    ax.axvline(1 / 400, color="0.5", ls=":", lw=0.8)
    ax.text(1 / 400, ax.get_ylim()[0] * 10, " 1/(400 t0)", fontsize=7, color="0.4")
    ax.set_xlabel("frequency  (1/t0)")
    ax.set_ylabel("PSD of (U - trend) / <U>")
    ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(HERE / name, dpi=120)
    plt.close(fig)


def fig_cycle(tag, name, smooth_t0=10.0):
    """Phase portrait (speed vs contact fraction near the intruder) and their cross-correlation."""
    meta, s = load(tag)
    t = s["t"] / meta["t0_steps"]
    v = -(s["vy"] - s["u_fluid"]) / meta["v_scale"]
    fr = s["n_contact_ring"] / np.maximum(s["n_near_ring"], 1)
    w = t > 0.1 * t[-1]
    dt = float(np.median(np.diff(t)))
    k = max(1, int(smooth_t0 / dt))
    vs = uniform_filter1d(v[w], k)
    fs = uniform_filter1d(fr[w], k)
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    sc = axes[0].scatter(fs, vs, c=t[w], s=1, cmap="viridis")
    fig.colorbar(sc, ax=axes[0], label="t / t0")
    axes[0].set_xlabel(f"contact fraction near intruder ({smooth_t0:g} t0 average)")
    axes[0].set_ylabel("intruder speed U / (a/t0)")
    a = vs - vs.mean()
    b = fs - fs.mean()
    lags = np.arange(-int(400 / dt), int(400 / dt) + 1)
    n = len(a)
    if n < 2 * len(lags):   # run too short (still running)
        plt.close(fig)
        return float("nan"), float("nan")
    cc = [np.dot(a[max(0, -L):n - max(0, L)], b[max(0, L):n - max(0, -L)]) / (n * a.std() * b.std()) for L in lags]
    axes[1].plot(lags * dt, cc)
    axes[1].axvline(0, color="0.6", lw=0.5)
    axes[1].set_xlabel("lag (t0): contact fraction later than speed for lag > 0")
    axes[1].set_ylabel("cross-correlation")
    axes[0].set_title(tag, fontsize=8)
    fig.tight_layout()
    fig.savefig(HERE / name, dpi=120)
    plt.close(fig)
    j = int(np.argmax(cc))
    return float(lags[j] * dt), float(cc[j])


def fig_validation():
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8))
    vf = HERE / "validate_single_disk.json"
    if vf.exists():
        v = json.loads(vf.read_text())
        for c in v["cases"]:
            t = np.array(c["t"])
            u = -(np.array(c["v"]) - np.array(c["u_fluid"]))
            axes[0].plot(t / c["steps"], u / c["u_rel"], lw=0.8,
                         label=f"R_h={c['r_h']:.0f}: K_sim/K_Hasimoto={c['ratio']:.3f}")
        axes[0].set_xlabel("t / run length")
        axes[0].set_ylabel("U(t) / U_terminal")
        axes[0].set_title("single disk in pure fluid", fontsize=9)
        axes[0].legend(fontsize=7)
    jf = HERE / "estimate_jamming.json"
    if jf.exists():
        j = json.loads(jf.read_text())
        for r in j["runs"]:
            c = np.array(r["curve"])
            axes[1].semilogy(c[:, 0], np.maximum(c[:, 1], 1e-12), color="C0" if r["mu"] == 0 else "C3", lw=0.8)
        axes[1].set_xlabel("area fraction phi")
        axes[1].set_ylabel("contact pressure after relaxation")
        axes[1].set_title("isotropic compression (blue mu=0, red mu=1)", fontsize=9)
    fig.tight_layout()
    fig.savefig(HERE / "fig_validation.png", dpi=120)
    plt.close(fig)


def exists(*tags):
    return [t for t in tags if (RUNS / f"{t}.json").exists()]


def main():
    fig_validation()
    fig_series(exists("heavy_p78_mu1_S3", "heavy_p78_mu0_S3"), "fig_series_p78_heavy.png",
               title="phi = 0.78, S = 3, heavy intruder (rho = 1000)")
    fig_series(exists("cal_p80_mu1_S10", "cal_p80_mu0_S10"), "fig_series_p80_light.png",
               title="phi = 0.80, S = 10, light intruder (rho = 4)")
    fig_series(exists("heavy_p80_mu1_S10", "heavy_p80_mu0_S10", "heavy_p80_mu0_S3", "heavy_p80_mu1_S10_rho100"),
               "fig_series_p80_heavy.png", title="phi = 0.80, heavy intruder: mu = 1 vs mu = 0 (S = 10; S = 3 = same speed), rho = 100")
    fig_series(exists("heavy_p80_mu1_S10", "heavy_p80_mu1_S10_seed2", "heavy_p80_mu1_S10_stiff",
                      "heavy_p80_mu1_S10_rho300"),
               "fig_series_p80_robust.png", title="phi = 0.80, S = 10, mu = 1: other packing; stiffer contacts; rho = 300")
    fig_series(exists("heavy_p82_mu1_S3", "heavy_p82_mu0_S3", "heavy_p81_mu1_S10"), "fig_series_p81_p82_heavy.png",
               title="at/above frictional shear jamming: phi = 0.81 (S = 10), 0.82 (S = 3; mu = 1 and 0)")
    fig_spectra(exists("heavy_p78_mu1_S3", "heavy_p78_mu0_S3", "heavy_p80_mu1_S10", "heavy_p80_mu0_S10",
                       "heavy_p80_mu0_S3", "heavy_p80_mu1_S10_seed2", "heavy_p81_mu1_S10", "heavy_p82_mu1_S3", "heavy_p82_mu0_S3"),
                "fig_spectra_heavy.png")
    lag = {}
    for t in exists("heavy_p80_mu1_S10", "heavy_p80_mu1_S10_seed2", "heavy_p80_mu1_S10_stiff", "heavy_p80_mu0_S10",
                    "heavy_p80_mu0_S3", "heavy_p78_mu1_S3", "heavy_p82_mu1_S3"):
        lag[t] = fig_cycle(t, f"fig_cycle_{t}.png")
        print(f"{t}: speed -> contact fraction cross-correlation max at lag {lag[t][0]:.1f} t0, value {lag[t][1]:.2f}")
    # oscillation period against intruder mass at phi = 0.80, S = 10, mu = 1
    mass = [("cal_p80_mu1_S10", 4), ("heavy_p80_mu1_S10_rho100", 100), ("heavy_p80_mu1_S10_rho300", 300),
            ("heavy_p80_mu1_S10", 1000), ("heavy_p80_mu1_S10_seed2", 1000), ("heavy_p80_mu1_S10_stiff", 1000)]
    byt = {t: analyse(t) for t, _ in mass if (RUNS / f"{t}.json").exists()}
    pts = [(rho, byt[t]["period"], t) for t, rho in mass if t in byt and byt[t].get("period")]
    if pts:
        fig, ax = plt.subplots(figsize=(5, 4))
        for rho, per, t in pts:
            lab = f"rho={rho:g}" + (", k_n x4" if "stiff" in t else "") + (", packing 2" if "seed2" in t else "")
            ax.loglog(rho, per, "o", label=lab)
        rr = np.array([30, 3000])
        ref = [p for r_, p, t in pts if t == "heavy_p80_mu1_S10"]
        if ref:
            ax.loglog(rr, ref[0] * np.sqrt(rr / 1000), "k--", lw=0.8, label="slope 1/2")
            ax.loglog(rr, ref[0] * (rr / 1000), "k:", lw=0.8, label="slope 1")
        ax.set_xlabel("intruder density / fluid density")
        ax.set_ylabel("mean period between speed peaks (t0)")
        ax.set_title("phi = 0.80, S = 10, mu = 1", fontsize=9)
        ax.legend(fontsize=7)
        fig.tight_layout()
        fig.savefig(HERE / "fig_period_mass.png", dpi=120)
        plt.close(fig)
        for rho, per, t in pts:
            print(f"period: {t} rho={rho} T={per:.0f} t0")
    if (RUNS / "heavy_p80_mu1_S10_final.npz").exists():
        fig_snapshot("heavy_p80_mu1_S10", "fig_snapshot_heavy_p80_mu1_S10.png")
    tags = sorted(p.stem for p in RUNS.glob("*.json"))
    rows = [analyse(t) for t in tags]
    (HERE / "analysis.json").write_text(json.dumps(rows, indent=1))
    for r in rows:
        if "U" in r:
            print(f"{r['tag']:28s} U={r['U']:.4f} std/U={r['U_std'] / abs(r['U']):.2f} "
                  f"spread={r['spread_rel']:.2f} f_peak={r['f_peak']:.4f} acf: T={r['acf_period']} C={r['acf_peak']:.2f} "
                  f"fric_ring={r['frac_contact_ring']:.3f} fric_all={r['frac_contact_all']:.3f} "
                  f"z={r['z_int']:.1f} t_end={r['t_end']:.0f} dist={r['dist_a']:.1f}a "
                  f"peaks={r['n_peaks']} T={r['period']} cv={r['period_cv']} p2p={r['p2p_rel']}")
    # flow curve of the intruder: U vs S for each (phi, mu, rho)
    groups = {}
    for r in rows:
        if "U" in r and r["tag"].startswith("cal"):
            groups.setdefault((r["phi"], r["mu"], r["rho"]), []).append(r)
    if groups:
        fig, axes = plt.subplots(1, 2, figsize=(10, 4))
        colors = {0.78: "C0", 0.8: "C1", 0.82: "C3"}
        for (phi, mu, rho), g in sorted(groups.items()):
            g = sorted(g, key=lambda q: q["load"])
            S = np.array([q["load"] for q in g])
            U = np.array([max(q["U"], 1e-5) for q in g])
            dU = np.array([q["U_std"] for q in g])
            st = dict(color=colors.get(round(phi, 2), "k"), ls="-" if mu > 0 else "--",
                      marker="o" if mu > 0 else "s", mfc="white" if mu == 0 else None, label=f"phi={phi} mu={mu:g}")
            axes[0].errorbar(S, U, yerr=np.minimum(dU, 0.9 * U), capsize=2, **st)
            axes[1].semilogx(S, [q["frac_contact_ring"] for q in g], **st)
        axes[0].set_xscale("log")
        axes[0].set_yscale("log")
        axes[0].set_xlabel("load  S = (W/2R) / sigma*")
        axes[0].set_ylabel("mean intruder speed  U / (a/t0)")
        axes[1].set_xlabel("load  S")
        axes[1].set_ylabel("fraction of near pairs in contact (h<0)")
        axes[0].legend(fontsize=7)
        fig.tight_layout()
        fig.savefig(HERE / "fig_flow_curve.png", dpi=120)
        plt.close(fig)


if __name__ == "__main__":
    main()
