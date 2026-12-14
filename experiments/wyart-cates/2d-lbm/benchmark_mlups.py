"""Throughput of the LBM kernels on this machine: CPU (numba) and GPU (Taichi, Vulkan).

Question: how many lattice-node updates per second (MLUPS) do our kernels reach, and how does that scale
with the grid size? These numbers feed the cost estimate in docs/lbm-feasibility.md.

Run:  NUMBA_NUM_THREADS=8 uv run benchmark_mlups.py
Out:  benchmark_mlups.json next to this script.

Measured, for square-ish grids with a disc of radius ny/18 (the settling geometry, nx = ny / 3):
  cpu_kernel : lbm_core.stream_collide alone (D2Q9 TRT, variable tau)
  cpu_full   : one full Wyart-Cates step of simulate_settling_cylinder.py (force + stream/collide +
               covering + f advection/relaxation), without the moving-window shift
  gpu_full   : the same full step of simulate_settling_cylinder_gpu.py (all kernels, no host sync)
MLUPS = nodes x steps / wall time / 1e6. Each case: warm-up, then a timed block of steps.
"""
import json
import os
import time
from pathlib import Path

import numpy as np

import lbm_core as lb
import wc_lbm as wc

HERE = Path(__file__).resolve().parent
SIZES = (360, 720, 1440, 2880)            # ny; nx = ny / 3
P = wc.params_vector(1e-3, 0.455, 0.457, 0.546, 1e-3 * 1e5, 5.1, 0.94, 0.1, 0.24, 2.5e-5, 1600.0, 1e-3)


def cpu_case(ny, full):
    nx = ny // 3
    R = ny / 18
    xc, yc = nx / 2, 6 * R
    f = lb.equilibrium(np.ones((ny, nx)), 0.0, 0.0)
    g = np.empty_like(f)
    tau = np.full((ny, nx), 0.6)
    rho, ux, uy, gd = np.ones((ny, nx)), np.zeros((ny, nx)), np.zeros((ny, nx)), np.zeros((ny, nx))
    phi, phi2 = np.zeros((ny, nx)), np.zeros((ny, nx))
    zeros = np.zeros(nx)

    def step(f, g, phi, phi2):
        if full:
            lb.disc_link_force(f, xc, yc, R)
        lb.stream_collide(f, g, tau, 3 / 16, xc, yc, R, -0.01, zeros, lb.TOP_OUTLET, 0.0, 0.0, rho, ux, uy, gd)
        if full:
            lb.move_disc(g, rho, ux, uy, xc, yc, yc - 0.01, R, -0.01)
            wc.advect_relax(phi, phi2, ux, uy, gd, xc, yc, R, P, tau)
        return g, f, phi2, phi

    for _ in range(5):
        f, g, phi, phi2 = step(f, g, phi, phi2)
    n = max(20, int(3e8 / (nx * ny)))
    t0 = time.perf_counter()
    for _ in range(n):
        f, g, phi, phi2 = step(f, g, phi, phi2)
    dt = time.perf_counter() - t0
    return nx * ny * n / dt / 1e6


def gpu_cases():
    import taichi as ti
    import simulate_settling_cylinder_gpu as gpu
    ti.init(arch=ti.vulkan, default_fp=ti.f64)
    out = {}
    for ny in SIZES:
        nx = ny // 3
        R = ny / 18
        k = gpu.build(nx, ny, R, 3 / 16, P, 1.25 * np.pi * R * R, -1e-6, 0.0)
        k["init"]()
        k["st"].from_numpy(np.array([nx / 2, 6 * R] + [0.0] * 14))
        fa, fb, pa, pb = k["f_a"], k["f_b"], k["phi_a"], k["phi_b"]

        def block(m, fa, fb, pa, pb):
            for _ in range(m):
                k["step"](fa, fb, pa, pb)
                fa, fb, pa, pb = fb, fa, pb, pa
            return fa, fb, pa, pb

        fa, fb, pa, pb = block(10, fa, fb, pa, pb)
        ti.sync()
        n = max(200, int(2e9 / (nx * ny)))
        t0 = time.perf_counter()
        fa, fb, pa, pb = block(n, fa, fb, pa, pb)
        ti.sync()
        dt = time.perf_counter() - t0
        out[ny] = nx * ny * n / dt / 1e6
        print(f"gpu_full ny={ny} nodes={nx * ny}: {out[ny]:.0f} MLUPS ({dt / n * 1e6:.0f} us/step)", flush=True)
    return out


def main():
    res = {"threads": os.environ.get("NUMBA_NUM_THREADS", "default"), "sizes_ny": SIZES,
           "cpu_kernel": {}, "cpu_full": {}, "gpu_full": {}}
    for ny in SIZES:
        for key, full in (("cpu_kernel", False), ("cpu_full", True)):
            res[key][ny] = cpu_case(ny, full)
            print(f"{key} ny={ny} nodes={ny * (ny // 3)}: {res[key][ny]:.0f} MLUPS", flush=True)
    res["gpu_full"] = gpu_cases()
    json.dump(res, open(HERE / "benchmark_mlups.json", "w"), indent=1)


if __name__ == "__main__":
    main()
