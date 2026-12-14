"""Desk estimate: cost of a resolved LBM-DEM simulation of a ball settling in a dense frictional suspension.

Question: how many lattice nodes, particles and time steps does an LBM-DEM run need to show a few
settling oscillations, and how long would it take on this machine?

Run:  uv run estimate_lbm_dem_cost.py
In:   benchmark_mlups.json (measured throughput; optional, defaults below are used if it is missing)
Out:  lbm_dem_cost.json next to this script (and a table on stdout)

Grid and particles (following Pradipto & Hayakawa, PRF 6, 033301, 2021 and Soft Matter 16, 945, 2020):
    lattice spacing dx = 0.2 a (a = particle radius); LBM step tied to the contact time,
    dt_LB = 0.6 sqrt(m/k_n) in their work. Container: width 6 a_I (as 12 cm / 2 cm), height 30 a_I
    (ASSUMPTION: room to settle for a few periods). Volume fraction phi = 0.55 (3D spheres) or area
    fraction 0.80 (2D disks) (ASSUMPTIONS: near the frictional jamming point of the particle model).
Time scales (ASSUMPTIONS, order-one factors not checked against a particle simulation):
    contact time       t_c = gamma0 eta_s / sigma*                     (Richards et al. 2019, Eq. 8)
    ball inertial time t_i = m / (6 pi eta_s a_I) = (2/9) rho_b a_I^2 / eta_s   (Stokes drag, solvent)
    epsilon = t_c / t_i = 4.5 gamma0 (rho / rho_b) (a / a_I)^2 / St*,
    with the onset Stokes number St* = rho a^2 sigma* / eta_s^2 (particle inertia at the onset stress).
    Richards' criterion: epsilon < 2e-5.
    Oscillation period P ~ 1e-3 t_i (from the 0D model: 0.15-0.3 s against t_i = 265 s).
    LBM step with tau = 1: dt_LB = dx^2 / (6 nu) -> dt_LB / t_c = 0.0667 St*.
Constraints: (1) epsilon < 2e-5; (2) overdamped particles, St* <= ST_MAX (viscous DST regime);
    (3) contact stiffness: overlap <= 1 % of a at 10 sigma*, k_n = 1000 sigma* a; DEM sub-steps per LBM
    step so that dt_DEM <= 0.6 sqrt(m/k_n); (4) resolve the contact time: dt_LB <= 0.1 t_c (if the viscous
    step is larger, the step is reduced; this needs tau closer to 1/2 or a finer lattice, ignored here).
For each ball size a_I / a we take the smallest St* that satisfies (1) with epsilon = 1e-5 and report
whether it violates (2).
Throughput: "ours" = measured full Wyart-Cates step of simulate_settling_cylinder_gpu.py on this GPU
(benchmark_mlups.json, D2Q9 f64; for 3D scaled by 9/19 for the larger stencil, ASSUMPTION);
"optimistic" = FluidX3D on the same GPU model (RX 7900 XTX, D3Q19 FP32/FP32: 3665 MLUPS, 93 bytes/cell,
https://github.com/ProjectPhysX/FluidX3D), for 2D scaled by 19/9 (ASSUMPTION: bandwidth bound).
"""
import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
GAMMA0 = 0.1
RHO_RATIO = 2.0              # rho_b / rho (cornstarch-like ball/suspension ~1.25-1.6; 2 is generous)
EPS_TARGET = 1e-5            # a factor 2 below Richards' 2e-5
ST_MAX = 1.0                 # largest onset Stokes number that we still call "overdamped"
PERIODS = 10                 # simulated periods incl. transient
WIDTH, HEIGHT = 6, 30        # container in ball radii
DX = 0.2                     # lattice spacing / a
BYTES_PER_NODE = {2: 9 * 2 * 4 + 20, 3: 93}   # FP32; 3D value from FluidX3D (93 B/cell)


def estimate(dim, ratio, glups, glups_opt, dem_rate):
    st = 4.5 * GAMMA0 / RHO_RATIO / ratio ** 2 / EPS_TARGET
    n_lin = ratio / DX
    nodes = (WIDTH * n_lin) ** (dim - 1) * HEIGHT * n_lin
    if dim == 3:
        vol = WIDTH ** 2 * HEIGHT * ratio ** 3                  # in a^3
        n_part = 0.55 * vol / (4 / 3 * np.pi)
    else:
        vol = WIDTH * HEIGHT * ratio ** 2
        n_part = 0.80 * vol / np.pi
    dt_over_tc = min(0.0667 * st, 0.1)                         # constraint (4): at least 10 steps per t_c
    steps_per_period = (1e-3 / EPS_TARGET) / dt_over_tc       # P / dt_LB = (1e-3 t_i / t_c) / (dt / t_c)
    substeps = max(1.0, np.sqrt(st) / 5.8)                     # dt_LB / (0.6 sqrt(m/k_n)), see docstring
    steps = PERIODS * steps_per_period
    t_fluid = nodes * steps / glups / 1e9
    t_fluid_opt = nodes * steps / glups_opt / 1e9
    t_dem = n_part * steps * substeps / dem_rate
    return {"dim": dim, "a_I_over_a": ratio, "St_star_needed": st, "overdamped": st <= ST_MAX,
            "dt_LB_over_t_c": dt_over_tc, "nodes": nodes, "particles": n_part,
            "memory_GB_f32": nodes * BYTES_PER_NODE[dim] / 1e9, "steps_per_period": steps_per_period,
            "dem_substeps": substeps, "total_steps": steps, "wall_fluid_h": t_fluid / 3600,
            "wall_dem_h": t_dem / 3600, "wall_total_h": (t_fluid + t_dem) / 3600,
            "wall_total_opt_h": (t_fluid_opt + t_dem) / 3600}


def main():
    glups = {2: 0.3, 3: 0.14}      # default GPU throughput in G node updates/s (overwritten by measurement)
    glups_opt = {2: 3.665 * 19 / 9, 3: 3.665}
    try:
        b = json.load(open(HERE / "benchmark_mlups.json"))
        best = max(b["gpu_full"].values()) / 1e3
        glups = {2: best, 3: best * 9 / 19}       # ASSUMPTION: D3Q19 ~ 19/9 more memory traffic per node
    except FileNotFoundError:
        pass
    dem_rate = 5e8                 # ASSUMPTION: particle-steps/s on the GPU incl. lubrication + contacts
    rows = []
    print(f"GPU throughput: ours 2D {glups[2]:.2f}, 3D {glups[3]:.2f} GLUPS; optimistic 2D {glups_opt[2]:.2f}, "
          f"3D {glups_opt[3]:.2f} GLUPS; DEM {dem_rate:.0e} particle-steps/s")
    print("dim  a_I/a   St*_needed  overdamped  nodes      particles  mem(GB)  steps/period  wall_ours(h)  wall_opt(h)")
    for dim in (2, 3):
        for ratio in (4.5, 10, 30, 100, 200, 300):
            r = estimate(dim, ratio, glups[dim], glups_opt[dim], dem_rate)
            rows.append(r)
            print(f"{dim}D  {ratio:6.1f}  {r['St_star_needed']:10.3g}  {str(r['overdamped']):10s}  "
                  f"{r['nodes']:9.2e}  {r['particles']:9.2e}  {r['memory_GB_f32']:7.2g}  "
                  f"{r['steps_per_period']:12.3g}  {r['wall_total_h']:12.3g}  {r['wall_total_opt_h']:11.3g}")
    json.dump({"assumptions": {"gamma0": GAMMA0, "rho_b_over_rho": RHO_RATIO, "eps_target": EPS_TARGET,
                               "St_max": ST_MAX, "periods": PERIODS, "container_aI": [WIDTH, HEIGHT],
                               "dx_over_a": DX, "glups": glups, "glups_optimistic": glups_opt,
                               "dem_rate": dem_rate},
               "rows": rows}, open(HERE / "lbm_dem_cost.json", "w"), indent=1)


if __name__ == "__main__":
    main()
