"""Variable-viscosity check: channel flow with a thick (nearly jammed) core and thin outer layers.

Question: how large a viscosity contrast eta_max / eta_min can the TRT collision handle, when the thin
fluid has tau close to 1/2 and the thick fluid has a large tau?

Run:  NUMBA_NUM_THREADS=8 uv run validate_viscosity_contrast.py
Out:  viscosity_contrast.json, viscosity_contrast.png (next to this script)

Set-up (lattice units): walls at x = 0 and x = NX (halfway bounce-back), periodic along y, flow driven by a
uniform body force G along y (Guo forcing). Viscosity: eta_hi for |x - NX/2| < A (the "jammed" core),
eta_lo outside. The interface lies on a cell face (sharp jump, the worst case).
Exact steady solution:  shear stress  sigma_xy = -G (x - NX/2),  du/dx = sigma_xy / eta(x),  u(0) = 0.
Scan: tau_lo - 1/2 in TAU_LO_MINUS_HALF, contrast C = eta_hi / eta_lo in CONTRASTS;
tau_hi - 1/2 = C (tau_lo - 1/2)  (one time step for both fluids: dt = (tau - 1/2) dx^2 / (3 nu)).
Measured: relative L2 error of u(x), error of the flow rate, stability (finite result), steps to steady state.
TRT magic parameter Lambda = 3/16. (TRT with this Lambda is known to reproduce piecewise-parabolic steady
profiles almost exactly, so part 1 tests the interface treatment, not the dynamics.)

Part 2, dynamic stability map: the Schäfer-Turek channel (validate_schaefer_turek.py, D = 20 nodes), but the
viscosity is tau_hi inside a ring r < 1.5 R around the cylinder ("jammed" shell) and tau_lo elsewhere,
contrast C = 1 or 1000. Inflow peak velocity U_MAX in lattice units. Stable = finite and max |u| < 0.5
after N_DYN steps. Cell Reynolds number Re_cell = U_max / nu_lo (one lattice spacing).
"""
import json
from pathlib import Path

import numpy as np
from numba import njit
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import lbm_core as lb

HERE = Path(__file__).resolve().parent
NX, A = 64, 16
TAU_LO_MINUS_HALF = (0.1, 0.01, 0.003)
CONTRASTS = (1, 10, 1e2, 1e3, 1e4, 1e5)
LAMBDAS = (3 / 16,)
U_TARGET = 0.02                      # peak lattice velocity of the exact solution


def exact(nu_lo, nu_hi, G):
    x = np.arange(NX) + 0.5
    xm = NX / 2
    nu = np.where(np.abs(x - xm) < A, nu_hi, nu_lo)
    # integrate du/dx = -G (s - xm) / nu(s) exactly, piecewise
    a = xm - A
    def u_of(s):
        s = np.minimum(s, xm)        # symmetric: evaluate on the left half
        thin = -G / nu_lo * (0.5 * np.minimum(s, a) ** 2 - xm * np.minimum(s, a))
        core = np.where(s > a, -G / nu_hi * ((0.5 * s ** 2 - xm * s) - (0.5 * a ** 2 - xm * a)), 0.0)
        return thin + core
    xs = np.where(x <= xm, x, NX - x)
    return u_of(xs), nu


@njit(cache=True)
def run_block(f, g, tau, lam, n, gy, rho, ux, uy, gd, zeros):
    for _ in range(n // 2):
        lb.stream_collide(f, g, tau, lam, 0.0, 0.0, -1.0, 0.0, zeros, lb.TOP_PERIODIC, 0.0, gy, rho, ux, uy, gd)
        lb.stream_collide(g, f, tau, lam, 0.0, 0.0, -1.0, 0.0, zeros, lb.TOP_PERIODIC, 0.0, gy, rho, ux, uy, gd)


def case(tlo, C, lam):
    nu_lo = tlo / 3
    nu_hi = C * nu_lo
    G = 1.0
    u1, _ = exact(nu_lo, nu_hi, G)
    G = U_TARGET / u1.max()
    u_ex, nu = exact(nu_lo, nu_hi, G)
    tau = np.tile(3 * nu + 0.5, (1, 1))
    f = lb.equilibrium(np.ones((1, NX)), 0.0, 0.0)
    g = f.copy()
    rho, ux, uy, gd = (np.ones((1, NX)), np.zeros((1, NX)), np.zeros((1, NX)), np.zeros((1, NX)))
    zeros = np.zeros(NX)
    t_diff = (NX / 2 - A) ** 2 / nu_lo + (2 * A) ** 2 / nu_hi
    block = int(max(1000, 0.05 * t_diff)) // 2 * 2
    max_steps = int(30 * t_diff) + 10000
    steps, prev, stable = 0, uy.copy(), True
    while steps < max_steps:
        run_block(f, g, tau, lam, block, G, rho, ux, uy, gd, zeros)
        steps += block
        if not np.all(np.isfinite(uy)):
            stable = False
            break
        change = np.abs(uy - prev).max() / U_TARGET
        prev = uy.copy()
        if change < 1e-9:
            break
    u = uy[0]
    if stable:
        l2 = float(np.sqrt(np.mean((u - u_ex) ** 2) / np.mean(u_ex ** 2)))
        q = float(u.sum() / u_ex.sum() - 1)
    else:
        l2 = q = float("nan")
    return {"tau_lo": 0.5 + tlo, "tau_hi": 0.5 + C * tlo, "contrast": C, "lambda": lam, "stable": stable,
            "l2_rel_error": l2, "flow_rate_error": q, "steps": steps, "converged": steps < max_steps,
            "profile": u.tolist() if stable else None, "exact": u_ex.tolist()}


DYN_TAU_LO = (0.03, 0.01, 0.003, 0.001)
DYN_U = (0.025, 0.05, 0.1)
DYN_C = (1, 1000)
N_DYN = 30000


def dyn_case(tlo, C, u_max, lam=3 / 16):
    n_d = 20
    nx, ny = 82, 440
    xc, yc, R = 40.0, 40.0, 10.0
    jj, ii = np.mgrid[0:ny, 0:nx]
    ring = (ii + 0.5 - xc) ** 2 + (jj + 0.5 - yc) ** 2 < (1.5 * R) ** 2
    tau = np.where(ring, 0.5 + C * tlo, 0.5 + tlo)
    xs = (np.arange(nx) + 0.5) / nx
    prof = 4 * u_max * xs * (1 - xs)
    f = lb.equilibrium(np.ones((ny, nx)), 0.0, 0.0)
    g = np.empty_like(f)
    rho, ux, uy, gd = (np.ones((ny, nx)), np.zeros((ny, nx)), np.zeros((ny, nx)), np.zeros((ny, nx)))
    ramp = 5000
    stable = True
    for n in range(N_DYN):
        s = min(1.0, n / ramp)
        lb.stream_collide(f, g, tau, lam, xc, yc, R, 0.0, prof * s, lb.TOP_OUTLET, 0.0, 0.0, rho, ux, uy, gd)
        f, g = g, f
        if n % 1000 == 999:
            um = np.sqrt(np.max(ux ** 2 + uy ** 2))
            if not np.isfinite(um) or um > 0.5:
                stable = False
                break
    fx, fy, _ = lb.disc_link_force(f, xc, yc, R)
    return {"tau_lo": 0.5 + tlo, "tau_hi": 0.5 + C * tlo, "contrast": C, "u_max": u_max,
            "re_cell": u_max / (tlo / 3), "re_D_thin": (2 / 3) * u_max * n_d / (tlo / 3),
            "stable": stable, "steps": n + 1, "lift_lattice": float(fx) if stable else None}


def main():
    dyn = []
    for C in DYN_C:
        for tlo in DYN_TAU_LO:
            for u in DYN_U:
                r = dyn_case(tlo, C, u)
                dyn.append(r)
                print(f"DYN C={C:5d} tau_lo={r['tau_lo']:.4f} tau_hi={r['tau_hi']:.3f} U={u:.3f} "
                      f"Re_cell={r['re_cell']:7.1f} stable={r['stable']} steps={r['steps']}", flush=True)
    out = []
    for lam in LAMBDAS:
        for tlo in TAU_LO_MINUS_HALF:
            for C in CONTRASTS:
                r = case(tlo, C, lam)
                out.append(r)
                print(f"Lambda={lam:.4f} tau_lo={r['tau_lo']:.4f} tau_hi={r['tau_hi']:9.3f} C={C:8.0e} "
                      f"stable={r['stable']} L2={r['l2_rel_error']:.2e} dQ={r['flow_rate_error']:+.2e} "
                      f"steps={r['steps']} conv={r['converged']}", flush=True)
    json.dump({"NX": NX, "A": A, "runs": out, "dynamic": dyn}, open(HERE / "viscosity_contrast.json", "w"), indent=1)

    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    for lam, ls in zip(LAMBDAS, ("-", "--")):
        for tlo in TAU_LO_MINUS_HALF:
            rs = [r for r in out if r["lambda"] == lam and r["tau_lo"] == 0.5 + tlo]
            ax[0].plot([r["contrast"] for r in rs], [r["l2_rel_error"] for r in rs], "o" + ls,
                       label=f"Λ={lam:.3g}, τ_lo−½={tlo:g}")
    ax[0].set_xscale("log"); ax[0].set_yscale("log"); ax[0].set_xlabel("contrast η_hi/η_lo")
    ax[0].set_ylabel("relative L2 error of u"); ax[0].legend(fontsize=7)
    ax[0].set_title("plug-core Poiseuille, sharp viscosity jump")
    r = next(r for r in out if r["lambda"] == 3 / 16 and r["contrast"] == 1e4 and abs(r["tau_lo"] - 0.503) < 1e-9)
    x = np.arange(NX) + 0.5
    ax[1].plot(x, r["exact"], "k-", label="exact")
    if r["profile"]:
        ax[1].plot(x, r["profile"], "r.", label="LBM")
    ax[1].set_xlabel("x (lattice)"); ax[1].set_ylabel("u_y (lattice)")
    ax[1].set_title("C = 1e4, τ_lo = 0.503, τ_hi = 30.5"); ax[1].legend()
    fig.tight_layout()
    fig.savefig(HERE / "viscosity_contrast.png", dpi=120)


if __name__ == "__main__":
    main()
