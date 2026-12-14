# 2D lattice Boltzmann: settling cylinder in a Wyart–Cates fluid

A "surrogate" continuum model of cornstarch on a lattice Boltzmann (LBM) grid. The local viscosity
eta(f) of the Wyart–Cates (WC) model sets the local relaxation time of the LBM collisions. The fraction
of frictional contacts f is a scalar field: it is transported with the flow and relaxes
(Richards et al. 2019, Eq. 11). Planar 2D: the "ball" is a cylinder (radius 2 cm) in a channel 12 cm wide.

Findings, numbers and verdict: `docs/lbm-feasibility.md`. In short: the scheme is validated (Schäfer–Turek
drag within 0.4–1.4 %, Stokes settling within 0.5 %). A cylinder with rho_b = 2600 kg/m^3 at phi = 0.458–0.465 shows
sustained stop-go oscillations (2–3 drops per second, drops from about 0.25 to 0.05 m/s), robust to grid, time
step and boundaries, but they depend on the viscosity cap, and with the regularisation `--ell` they become a periodic,
grid-converged limit cycle (4 Hz at ell = 2 mm) whose frequency depends on ell.

## Files

| File | What it is |
|---|---|
| `lbm_core.py` | numba kernels: D2Q9 TRT stream/collide with a tau field, moving bounce-back on a disc, force by momentum exchange, covering/uncovering, window shift, optional symmetry plane |
| `wc_lbm.py` | WC model (eta(f), f_hat) and the f step: MUSCL advection + exact exponential relaxation, then the new tau field |
| `validate_schaefer_turek.py` | Newtonian benchmark: Schäfer & Turek 2D-1 (Re = 20), C_D, C_L, Δp at 20/40/80 nodes per diameter |
| `validate_viscosity_contrast.py` | variable viscosity: plug-core channel flow with a sharp viscosity jump (exact solution) at contrasts 1–1e5, and a dynamic stability map (flow past a cylinder in a thick shell) |
| `simulate_settling_cylinder.py` | the settling cylinder in the WC fluid on the CPU (numba). All options: `--help` |
| `simulate_settling_cylinder_gpu.py` | the same algorithm in Taichi (GPU, Vulkan, f64); same options plus `--arch` |
| `plot_settling_summary.py` | table (`settling_summary.json`) and figures of all `settle_*.json` runs; `settling_key_runs.png` = grid, cap and ell checks of the oscillating case |
| `benchmark_mlups.py` | throughput (MLUPS) of the CPU and GPU kernels vs grid size |
| `estimate_lbm_dem_cost.py` | desk estimate of a resolved LBM–DEM run (Part B of the feasibility study) |

## Run

Use at most 8 CPU threads (shared machine):

    NUMBA_NUM_THREADS=8 uv run validate_schaefer_turek.py
    NUMBA_NUM_THREADS=8 uv run validate_viscosity_contrast.py
    uv run simulate_settling_cylinder_gpu.py --rho-b 2000 --phi 0.46 --T 4          # one run, ~1.5 min
    uv run simulate_settling_cylinder_gpu.py --rho-b 2600 --phi 0.458 --T 4 --half  # symmetry plane, oscillates
    uv run simulate_settling_cylinder_gpu.py --rho-b 2600 --phi 0.458 --T 4 --half --ell 0.002  # periodic, 4 Hz
    NUMBA_NUM_THREADS=8 uv run simulate_settling_cylinder.py --newtonian 10 --T 0.3 # CPU, Stokes check
    uv run plot_settling_summary.py
    NUMBA_NUM_THREADS=8 uv run benchmark_mlups.py
    uv run estimate_lbm_dem_cost.py

Each settling run writes `settle_<tag>.json` (time series every 1 ms of depth, velocity, lift, max f, max gdot,
max tau, max lattice velocity, density range; summary with mean, rms, peak-to-peak and spectral peak) and `settle_<tag>.png`
(velocity trace, spectrum, three snapshots of f around the cylinder). The tag encodes the options;
GPU runs end in `_gpu`.

## Model choices in short

- Lab frame with a moving window (18 R high): the grid shifts by one row when the cylinder has moved by
  one node. Fluid ahead is at rest (wall at the bottom), the top is open.
- Coupling: moving bounce-back without interior fluid; the velocity-dependent part of the bounce-back
  force is implicit, `(M + K) U_new = M U + F0 + W`. Stable for rho_b / rho = 1.25 and 1.6 without
  extra stabilisation.
- Options for the sensitivity checks: `--nr` (resolution), `--u-ref` (time step / Mach number), `--eta-max`
  (viscosity cap), `--half` (symmetry plane), `--h-window`/`--y-ball` (window size), `--lam` (TRT),
  `--ell` (GPU only: f_hat from the stress smoothed over a length ell; a numerical regularisation).
- Time step from the Mach limit: 2 m/s maps to lattice velocity 0.05, i.e. dt = 2.5e-5 s at R/dx = 20.
  Then tau = 0.5017 for f = 0 and tau = 2.9 for f = 1 at phi = 0.455.
