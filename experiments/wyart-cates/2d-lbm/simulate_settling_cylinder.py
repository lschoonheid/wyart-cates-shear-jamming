"""Settling cylinder in a Wyart-Cates (WC) shear-thickening fluid, lattice Boltzmann, planar 2D (CPU, numba).

Question: does a heavy cylinder that settles in the continuum WC model of cornstarch show sustained
velocity oscillations, like the sphere of von Kann et al. (PRE 87, 042301, 2013)?

Run:  NUMBA_NUM_THREADS=8 uv run simulate_settling_cylinder.py [--rho-b 2000] [--phi 0.455] [--nr 20] [--T 3]
      (uv run simulate_settling_cylinder.py --help lists all options)
Out:  settle_<tag>.json (time series + summary), settle_<tag>.png (velocity, spectrum, f snapshots),
      next to this script. <tag> encodes the options.

Model: see wc_lbm.py (eta(f), f_hat(sigma), Richards Eq. 11 for f). Incompressible Navier-Stokes is
approximated by D2Q9 LBM with the TRT collision (lbm_core.py); tau_plus(x, t) from eta(f(x, t)).
Parameters (Richards et al. 2019 cornstarch fit): phi_m = 0.457, phi_0 = 0.546, sigma* = 5.1 Pa,
beta = 0.94, gamma0 = 0.1, t_r = 0.24 s, eta_s = 1e-3 Pa s; phi = 0.455 (default).
Note: phi < phi_m, so eta(f = 1) = eta_s (1 - phi/phi_m)^-2 = 5.2e4 eta_s is finite. The cap eta_max
(default 1e5 eta_s) is then inactive; --eta-max 1e4 tests a cap that is active.
Geometry: cylinder radius R = 2 cm, channel width 12 cm (walls at x = +-6 cm), cylinder on the axis.
Suspension density rho = 1600 kg/m^3; cylinder density rho_b; gravity only acts on the cylinder, through its
net weight per length (rho_b - rho) pi R^2 g (the uniform hydrostatic part cancels).
Frame: LAB frame with a moving window. The grid (height 18 R) follows the cylinder: when the cylinder has
moved one node down, all fields shift one row up; a new row of fluid at rest with f = 0 enters at the
bottom. Bottom = wall at rest (fluid ahead of the cylinder is at rest; closed container), top = open
(equilibrium at rho = 1). Start: everything at rest, f = 0.
Coupling (added-mass stability): moving bounce-back without interior fluid (Ladd 1994 rule, Aidun et al.
1998 covering/uncovering impulses, equilibrium refill). The bounce-back term that depends on the cylinder
velocity U is treated IMPLICITLY: the force on the disc is F = F0 - K U_new, so
    (M + K) U_new = M U + F0 + W (+ impulse of covered/uncovered nodes),   M = rho_b pi R^2.
Optional virtual-mass stabilisation (--cv, Schwarzmeier et al. 2023): C_v rho V a_old is added on both sides.
Option --half: only 0 < x < 6 cm with a symmetry plane (specular reflection) on the axis; this forbids
asymmetric vortex shedding, the closest planar analogue of an axisymmetric computation.
Option --ell (GPU version only): f_hat is evaluated with the local stress smoothed over a length ell
(n = 2.5 (ell/dx)^2 explicit diffusion passes, kappa = 0.2, inside the fluid). Without it the model has no
length scale and the jammed layers are one or two grid cells thick (ASSUMPTION: a numerical regularisation,
not a calibrated physical length).
Time step: dt = U_LAT * dx / U_REF (lattice Mach limit). Resolution: R / dx = --nr nodes.
Summary: after --t-skip, the mean, rms and peak-to-peak of the velocity and the strongest frequency of its
spectrum.
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import lbm_core as lb
import wc_lbm as wc

HERE = Path(__file__).resolve().parent

# ---- fixed physical parameters (SI)
RHO = 1600.0                 # suspension density
R_CYL = 0.02                 # cylinder radius
HALF_WIDTH = 0.06            # walls at x = +-6 cm
G = 9.81
ETA_S, PHI_M, PHI_0, SIG_STAR, BETA, GAMMA0, T_R = 1e-3, 0.457, 0.546, 5.1, 0.94, 0.1, 0.24
H_WINDOW = 18                # window height in R
Y_BALL = 6                   # cylinder centre above the bottom of the window, in R
LAMBDA = 3 / 16              # TRT magic parameter


def get_args(argv=None):
    a = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    a.add_argument("--rho-b", type=float, default=2000.0, help="cylinder density kg/m^3")
    a.add_argument("--phi", type=float, default=0.455)
    a.add_argument("--nr", type=int, default=20, help="lattice nodes per radius")
    a.add_argument("--T", type=float, default=3.0, help="simulated time (s)")
    a.add_argument("--u-ref", type=float, default=2.0, help="velocity (m/s) that maps to U_LAT")
    a.add_argument("--u-lat", type=float, default=0.05, help="lattice velocity of u_ref (Mach control)")
    a.add_argument("--eta-max", type=float, default=1e5, help="viscosity cap in units of eta_s")
    a.add_argument("--eta-min", type=float, default=0.0, help="optional numerical viscosity floor (eta_s)")
    a.add_argument("--cv", type=float, default=0.0, help="virtual-mass coefficient (0 = off)")
    a.add_argument("--newtonian", type=float, default=0.0, help="if > 0: Newtonian fluid with this eta (Pa s)")
    a.add_argument("--t-skip", type=float, default=1.0, help="transient excluded from the summary (s)")
    a.add_argument("--lam", type=float, default=LAMBDA, help="TRT magic parameter")
    a.add_argument("--half", action="store_true",
                   help="half domain 0 < x < 6 cm with a symmetry plane on the axis (no asymmetric shedding)")
    a.add_argument("--ell", type=float, default=0.0,
                   help="GPU only: smoothing length (m) of the stress used in f_hat (nonlocal regularisation)")
    a.add_argument("--h-window", type=int, default=H_WINDOW, help="window height in R")
    a.add_argument("--y-ball", type=int, default=Y_BALL, help="cylinder centre above the window bottom, in R")
    a.add_argument("--tag", type=str, default="", help="extra text in the output names")
    a.add_argument("--no-plot", action="store_true")
    return a.parse_args(argv)


def tag_of(a):
    t = f"rb{a.rho_b:.0f}_phi{a.phi:.4f}_nr{a.nr}_T{a.T:g}"
    if a.newtonian > 0:
        t = f"newt{a.newtonian:g}_rb{a.rho_b:.0f}_nr{a.nr}_T{a.T:g}"
    if a.eta_max != 1e5:
        t += f"_cap{a.eta_max:.0e}"
    if a.eta_min > 0:
        t += f"_floor{a.eta_min:g}"
    if a.cv > 0:
        t += f"_cv{a.cv:g}"
    if a.u_lat != 0.05 or a.u_ref != 2.0:
        t += f"_ma{a.u_lat / a.u_ref:.3g}"
    if a.lam != LAMBDA:
        t += f"_lam{a.lam:.3g}"
    if a.half:
        t += "_half"
    if a.ell > 0:
        t += f"_ell{a.ell * 1e3:g}mm"
    if a.h_window != H_WINDOW or a.y_ball != Y_BALL:
        t += f"_win{a.h_window}-{a.y_ball}"
    return t + (f"_{a.tag}" if a.tag else "")


def summarize(t, u, t_skip):
    m = t >= t_skip
    if m.sum() < 16:
        return {}
    tt, uu = t[m], u[m]
    du = uu - uu.mean()
    dt = np.median(np.diff(tt))
    spec = np.abs(np.fft.rfft(du * np.hanning(len(du))))
    fr = np.fft.rfftfreq(len(du), dt)
    k = 1 + np.argmax(spec[1:])
    return {"t_from": float(tt[0]), "t_to": float(tt[-1]), "u_mean": float(uu.mean()),
            "u_rms": float(du.std()), "u_peak_to_peak": float(uu.max() - uu.min()),
            "u_min": float(uu.min()), "u_max": float(uu.max()), "f_peak_hz": float(fr[k]),
            "spectrum_hz": fr.tolist(), "spectrum": (spec / spec.max()).tolist()}


def simulate(a):
    dx = R_CYL / a.nr
    dt = a.u_lat * dx / a.u_ref
    nx = int(round((1 if a.half else 2) * HALF_WIDTH / dx))
    ny = a.h_window * a.nr
    R = float(a.nr)
    xc, yc = (0.0 if a.half else nx / 2), float(a.y_ball * a.nr)
    p = wc.params_vector(ETA_S, a.phi, PHI_M, PHI_0, a.eta_max * ETA_S, SIG_STAR, BETA, GAMMA0, T_R, dt, RHO, dx)
    if a.newtonian > 0:                       # Newtonian: eta_s = eta, no thickening (phi = 0 -> eta = eta_s)
        p[wc.P_ETA_S], p[wc.P_PHI], p[wc.P_SIG] = a.newtonian, 0.0, 1e30
    if a.eta_min > 0:                         # floor: raise eta_s so that eta(f = 0) = eta_min
        eta0 = wc.viscosity(0.0, p)
        if a.eta_min * ETA_S > eta0:
            p[wc.P_ETA_S] *= a.eta_min * ETA_S / eta0
    nu_lat = lambda eta: eta / RHO * dt / dx ** 2
    eta_lo = float(wc.viscosity(0.0, p))
    eta_hi = float(wc.viscosity(1.0, p))
    info = {"dx_m": dx, "dt_s": dt, "nx": nx, "ny": ny, "eta_f0": eta_lo, "eta_f1": eta_hi,
            "contrast": eta_hi / eta_lo, "tau_min": 3 * nu_lat(eta_lo) + 0.5, "tau_max": 3 * nu_lat(eta_hi) + 0.5,
            "cell_Re_at_u_ref": a.u_ref * dx * RHO / eta_lo}
    print(json.dumps(info), flush=True)

    area = np.pi * R ** 2 * (0.5 if a.half else 1.0)    # half domain: half the disc, half its weight
    M = a.rho_b / RHO * area
    W = -(a.rho_b - RHO) / RHO * area * G * dt ** 2 / dx
    VM = a.cv * area                          # virtual mass (lattice, rho0 = 1)
    sym = bool(a.half)

    f = lb.equilibrium(np.ones((ny, nx)), 0.0, 0.0)
    g = np.empty_like(f)
    rho, ux, uy, gd = np.ones((ny, nx)), np.zeros((ny, nx)), np.zeros((ny, nx)), np.zeros((ny, nx))
    phi = np.zeros((ny, nx))
    phi2 = np.zeros_like(phi)
    tau = np.full((ny, nx), info["tau_min"])
    zeros = np.zeros(nx)
    feq_rest = lb.WT.copy()
    U, U_prev, shifts = 0.0, 0.0, 0
    n_steps = int(round(a.T / dt))
    rec_every = max(1, int(round(2e-4 / dt)))          # record every 0.2 ms
    snap_times = list(np.linspace(0, a.T, 7)[1:])
    rec, snaps = [], []
    t0 = time.time()
    status = "ok"
    for n in range(n_steps):
        f0x, f0y, kyy = lb.disc_link_force(f, xc, yc, R, sym)
        acc_old = U - U_prev
        U_prev = U
        U = (M * U + f0y + W + VM * acc_old) / (M + kyy + VM)
        lb.stream_collide(f, g, tau, a.lam, xc, yc, R, U, zeros, lb.TOP_OUTLET, 0.0, 0.0, rho, ux, uy, gd, sym)
        f, g = g, f
        yc_new = yc + U
        imp = lb.move_disc(f, rho, ux, uy, xc, yc, yc_new, R, U)
        U += imp / (M + VM)
        yc = yc_new
        wc.advect_relax(phi, phi2, ux, uy, gd, xc, yc, R, p, tau)
        phi, phi2 = phi2, phi
        while yc < a.y_ball * a.nr - 1:                    # moving window
            lb.shift_up(f, feq_rest)
            for arr, v in ((rho, 1.0), (ux, 0.0), (uy, 0.0), (phi, 0.0), (tau, info["tau_min"])):
                lb.shift_up(arr[None], np.array([v]))
            yc += 1.0
            shifts += 1
        if n % rec_every == 0:
            t = (n + 1) * dt
            fl = phi[phi > 0]
            umax = np.sqrt((ux ** 2 + uy ** 2).max())
            rec.append((t, -(yc + shifts - a.y_ball * a.nr) * dx, -U * dx / dt, f0x * dx ** 3 / dt ** 2 * RHO,
                        float(phi.max()), float(np.abs(gd).max() / dt), float(tau.max()), float(umax),
                        float(rho.min()), float(rho.max())))
            if not np.isfinite(U) or not np.isfinite(umax) or umax > 0.4:
                status = "unstable" if not np.isfinite(umax) or umax > 0.4 else "nan"
                print(f"STOP t={t:.4f}: {status} (max |u| lattice = {umax})", flush=True)
                break
            if n % (rec_every * 500) == 0:
                el = time.time() - t0
                print(f"t={t:.3f}s U={-U * dx / dt:+.4f} m/s fmax={phi.max():.3f} tau_max={tau.max():.2f} "
                      f"Ma={umax * np.sqrt(3):.3f} wall={el:.0f}s", flush=True)
        if snap_times and (n + 1) * dt >= snap_times[0]:
            snap_times.pop(0)
            snaps.append(((n + 1) * dt, phi.copy(), np.hypot(ux, uy) * dx / dt, yc))
    wall = time.time() - t0
    arr = np.array(rec)
    res = {"args": vars(a), "info": info, "status": status, "steps": n + 1, "wall_s": wall,
           "mlups": nx * ny * (n + 1) / wall / 1e6, "wall_per_sim_s": wall / ((n + 1) * dt),
           "columns": ["t", "depth_m", "U_down_mps", "lift_N_per_m", "f_max", "gdot_max", "tau_max",
                       "umax_lattice", "rho_min", "rho_max"],
           "series": arr.tolist()}
    res["summary"] = summarize(arr[:, 0], arr[:, 2], a.t_skip) if status == "ok" else {}
    return res, snaps


def compact(res, every=5):
    """Copy of res for the JSON file: time series every `every` records (1 ms), spectrum arrays dropped."""
    out = dict(res)
    out["series"] = [[float(f"{v:.6g}") for v in row] for row in res["series"][::every]]
    out["series_note"] = f"every {every}th record (records every 0.2 ms)"
    out["summary"] = {k: v for k, v in res.get("summary", {}).items() if k not in ("spectrum", "spectrum_hz")}
    return out


def plot(res, snaps, path):
    arr = np.array(res["series"])
    fig = plt.figure(figsize=(13, 7))
    ax1 = fig.add_subplot(2, 3, (1, 2))
    ax1.plot(arr[:, 0], arr[:, 2], lw=0.8)
    ax1.set_xlabel("t (s)"); ax1.set_ylabel("settling velocity (m/s)")
    ax1.set_title(f"{res['args']['tag'] or ''} rho_b={res['args']['rho_b']:.0f}, phi={res['args']['phi']}, "
                  f"R/dx={res['args']['nr']}, status={res['status']}")
    ax1b = ax1.twinx()
    ax1b.plot(arr[:, 0], arr[:, 4], "r-", lw=0.5, alpha=0.6)
    ax1b.set_ylabel("max f", color="r")
    s = res.get("summary", {})
    ax2 = fig.add_subplot(2, 3, 3)
    if s:
        ax2.plot(s["spectrum_hz"], s["spectrum"])
        ax2.set_xlim(0, min(100, s["spectrum_hz"][-1]))
        ax2.set_title(f"peak {s['f_peak_hz']:.2f} Hz, mean U {s['u_mean']:.3f} m/s")
    ax2.set_xlabel("frequency (Hz)"); ax2.set_ylabel("|FFT| (norm.)")
    a = res["args"]
    nr = a["nr"]
    for k, (t, ph, sp, yc) in enumerate(snaps[-3:]):
        if a.get("half"):                                 # mirror the half domain for display
            ph = np.concatenate([ph[:, ::-1], ph], axis=1)
            sp = np.concatenate([sp[:, ::-1], sp], axis=1)
        ax = fig.add_subplot(2, 3, 4 + k)
        ny, nx = ph.shape
        j0, j1 = max(int(yc - 3 * nr), 0), min(int(yc + 7 * nr), ny)
        sub = ph[j0:j1]
        ext = [-nx / 2 / nr * 2, nx / 2 / nr * 2, (j0 - yc) / nr * 2, (j1 - yc) / nr * 2]   # cm (R = 2 cm)
        im = ax.imshow(sub, origin="lower", cmap="magma", vmin=0, vmax=1, extent=ext, aspect="equal")
        ax.contour(sp[j0:j1], levels=8, colors="c", linewidths=0.4, extent=ext)
        ax.add_patch(plt.Circle((0, 0), 2.0, color="0.7"))
        ax.set_title(f"f at t = {t:.2f} s (cyan: |u| contours)", fontsize=9)
        ax.set_xlabel("x (cm)"); ax.set_ylabel("y - y_ball (cm)")
    if snaps:
        fig.colorbar(im, ax=fig.axes[-1], fraction=0.05)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


def main(argv=None):
    a = get_args(argv)
    if a.ell > 0:
        raise SystemExit("--ell is implemented in simulate_settling_cylinder_gpu.py only")
    tag = tag_of(a)
    res, snaps = simulate(a)
    json.dump(compact(res), open(HERE / f"settle_{tag}.json", "w"))
    s = res["summary"]
    print(f"{tag}: status={res['status']} wall={res['wall_s']:.0f}s MLUPS={res['mlups']:.0f} "
          f"wall/sim-s={res['wall_per_sim_s']:.0f}", flush=True)
    if s:
        print(f"  U mean {s['u_mean']:.4f} m/s, rms {s['u_rms']:.4f}, p2p {s['u_peak_to_peak']:.4f}, "
              f"peak frequency {s['f_peak_hz']:.2f} Hz", flush=True)
    if not a.no_plot:
        plot(res, snaps, HERE / f"settle_{tag}.png")


if __name__ == "__main__":
    main()
