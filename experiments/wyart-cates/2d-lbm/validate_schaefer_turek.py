"""Validate the LBM kernel: steady flow past a cylinder, Schäfer & Turek (1996) benchmark 2D-1 (Re = 20).

Question: how large is the error of our D2Q9 TRT kernel with simple (staircase) bounce-back on a cylinder,
the same boundary rule that the settling-cylinder runs use?

Run:  NUMBA_NUM_THREADS=8 uv run validate_schaefer_turek.py
Out:  schaefer_turek.json, schaefer_turek.png (next to this script)

Benchmark (Schäfer & Turek 1996, reference values of John 2004 / featflow):
    channel H = 0.41 m wide, L = 2.2 m long; cylinder D = 0.1 m with centre 0.2 m from the inlet and
    0.2 m from one wall; parabolic inflow u = 4 U_max s (H - s) / H^2, U_max = 0.3 m/s; nu = 1e-3 m^2/s;
    U_mean = 2 U_max / 3 = 0.2 m/s, Re = U_mean D / nu = 20.
    C_D = 2 F_D / (rho U_mean^2 D) = 5.57953523384,  C_L = 2 F_L / (rho U_mean^2 D) = 0.010618948146,
    dp = p(front) - p(back) = 0.11752016697 Pa (rho = 1). Both points lie ON the cylinder surface:
    we extrapolate p linearly from the two nearest fluid rows.
Our frame: the channel is VERTICAL (flow along +y; the walls are at x = 0 and x = H). Inlet = moving
bounce-back with the parabolic profile; outlet = equilibrium at rho = 1 (open). Lift = force along +x
(towards the far wall), which maps to +y of the benchmark.
Lattice: D/dx = 20, 40, 80 nodes per diameter, diffusive scaling (tau = 0.7 at all resolutions).
"""
import json
import time
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import lbm_core as lb

HERE = Path(__file__).resolve().parent
REF = {"C_D": 5.57953523384, "C_L": 0.010618948146, "dp": 0.11752016697}
H, L, D, XC, YC, U_MAX_PHYS, NU_PHYS = 0.41, 2.2, 0.1, 0.2, 0.2, 0.3, 1e-3
RESOLUTIONS = tuple(int(a) for a in __import__("sys").argv[1:]) or (20, 40, 80)          # nodes per diameter
TAU = 0.7
LAMBDA = 3 / 16


def surface_value(a, x, y_surf, side):
    """Value at a point on the cylinder surface: linear extrapolation along y from the two nearest fluid rows
    (side = -1: rows below the point, +1: rows above), each interpolated linearly in x."""
    xi = x - 0.5
    i0 = int(np.floor(xi))
    tx = xi - i0
    if side < 0:
        j1 = int(np.floor(y_surf - 0.5))
        if j1 + 0.5 >= y_surf:
            j1 -= 1
        j2 = j1 - 1
    else:
        j1 = int(np.ceil(y_surf - 0.5))
        if j1 + 0.5 <= y_surf:
            j1 += 1
        j2 = j1 + 1
    v1 = (1 - tx) * a[j1, i0] + tx * a[j1, i0 + 1]
    v2 = (1 - tx) * a[j2, i0] + tx * a[j2, i0 + 1]
    y1, y2 = j1 + 0.5, j2 + 0.5
    return v1 + (v1 - v2) * (y_surf - y1) / (y1 - y2)


def run(n_d):
    dx = D / n_d
    nx, ny = round(H / dx), round(L / dx)
    nu = (TAU - 0.5) / 3
    u_mean = nu * 20 / n_d                     # Re = 20
    u_max = 1.5 * u_mean
    dt = u_mean / 0.2 * dx                     # physical time step
    xs = (np.arange(nx) + 0.5) / nx            # s / H
    profile = 4 * u_max * xs * (1 - xs)
    xc, yc, R = XC / dx, YC / dx, 0.5 * D / dx

    f = lb.equilibrium(np.ones((ny, nx)), 0.0, 0.0)
    g = np.empty_like(f)
    tau = np.full((ny, nx), TAU)
    rho, ux, uy, gd = (np.ones((ny, nx)), np.zeros((ny, nx)), np.zeros((ny, nx)), np.zeros((ny, nx)))
    ramp = int(1.0 / dt)                       # 1 s smooth start
    check = max(200, int(0.1 / dt))
    hist, last, t0 = [], None, time.time()
    n = 0
    while True:
        s = min(1.0, n / ramp)
        ub = profile * np.sin(0.5 * np.pi * s) ** 2
        lb.stream_collide(f, g, tau, LAMBDA, xc, yc, R, 0.0, ub, lb.TOP_OUTLET, 0.0, 0.0, rho, ux, uy, gd)
        f, g = g, f
        n += 1
        if n % check == 0:
            fx, fy, _ = lb.disc_link_force(f, xc, yc, R)
            cd = 2 * fy / (u_mean ** 2 * 2 * R)
            cl = 2 * fx / (u_mean ** 2 * 2 * R)
            hist.append((n * dt, cd, cl))
            if n > ramp and last is not None and abs(cd - last) < 1e-6 * abs(cd):
                break
            last = cd
            if n * dt > 40:
                break
    wall = time.time() - t0
    p = (rho - 1) / 3
    front = surface_value(p, XC / dx, 0.15 / dx, -1)
    back = surface_value(p, XC / dx, 0.25 / dx, +1)
    dp = (front - back) * (0.2 / u_mean) ** 2   # back to SI with rho = 1 kg/m^3
    res = {"nodes_per_D": n_d, "nx": nx, "ny": ny, "tau": TAU, "u_max_lattice": u_max, "dt_s": dt,
           "steps": n, "simulated_s": n * dt, "wall_s": wall, "mlups": nx * ny * n / wall / 1e6,
           "C_D": cd, "C_L": cl, "dp": dp,
           "err_C_D_pct": 100 * (cd / REF["C_D"] - 1), "err_C_L_pct": 100 * (cl / REF["C_L"] - 1),
           "err_dp_pct": 100 * (dp / REF["dp"] - 1), "history": hist}
    print(f"D/dx={n_d:3d}  C_D={cd:.4f} ({res['err_C_D_pct']:+.2f}%)  C_L={cl:.5f} ({res['err_C_L_pct']:+.1f}%)"
          f"  dp={dp:.4f} ({res['err_dp_pct']:+.2f}%)  steps={n}  {wall:.0f}s  {res['mlups']:.0f} MLUPS", flush=True)
    return res, (ux, uy, nx, ny, dx)


def main():
    results, fields = [], None
    for n_d in RESOLUTIONS:
        r, fields = run(n_d)
        results.append(r)
    json.dump({"reference": REF, "lambda": LAMBDA, "runs": results}, open(HERE / "schaefer_turek.json", "w"), indent=1)

    fig, ax = plt.subplots(1, 2, figsize=(10, 4))
    nd = np.array([r["nodes_per_D"] for r in results])
    for key, mk in (("err_C_D_pct", "o-"), ("err_C_L_pct", "s-"), ("err_dp_pct", "^-")):
        ax[0].plot(nd, [abs(r[key]) for r in results], mk, label=key.replace("err_", "").replace("_pct", ""))
    ax[0].set_xscale("log"); ax[0].set_yscale("log"); ax[0].set_xlabel("nodes per diameter")
    ax[0].set_ylabel("|error| (%)"); ax[0].legend(); ax[0].set_title("Schäfer–Turek 2D-1 (Re = 20)")
    ux, uy, nx, ny, dx = fields
    sp = np.hypot(ux, uy)
    ax[1].imshow(sp.T, origin="lower", extent=[0, ny * dx, 0, nx * dx], cmap="viridis")
    ax[1].set_xlabel("y (flow direction) [m]"); ax[1].set_ylabel("x [m]"); ax[1].set_title("|u|, finest run")
    fig.tight_layout()
    fig.savefig(HERE / "schaefer_turek.png", dpi=120)


if __name__ == "__main__":
    main()
