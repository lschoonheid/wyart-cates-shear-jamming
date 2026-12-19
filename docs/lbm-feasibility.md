# Lattice Boltzmann for the settling-ball oscillations: feasibility

Question: can lattice Boltzmann (LBM) simulate a ball (here: a cylinder) settling in a dense
shear-thickening (cornstarch) suspension, (A) as a continuum Wyart–Cates fluid on the lattice, and
(B) as a resolved particle simulation (LBM–DEM)?

Written 2026-12-14. Code and raw results: `experiments/wyart-cates/2d-lbm/` (README there; every number
below is in a `settle_*.json`, `settling_summary.json`, `schaefer_turek.json`, `viscosity_contrast.json`,
`benchmark_mlups.json` or `lbm_dem_cost.json` in that folder).
Claims marked *(assessment)* or *(assumption)* are our own reasoning, not measured or taken from a source.

## Verdict

- **(A) Surrogate LBM: feasible, and it produces sustained stop-go oscillations, but the details depend
  on two model choices (the viscosity cap and a regularisation length).** Planar 2D, cylinder R = 2 cm in a
  12 cm channel, rho_b = 2600 kg/m^3, phi = 0.458 (just above phi_m = 0.457, so the suspension can shear-jam):
  - Pure local WC model (no length scale): irregular stop-go oscillations, sustained for 12 s (about 30
    events): mean 0.19 m/s, drops from about 0.25 to 0.03–0.10 m/s, 2–3 drops per second (spectral peak
    2.3–3.3 Hz). Robust to grid (R/dx = 20 → 40), time step / Mach number (factor 4), window size, TRT
    parameter and symmetry plane. NOT robust to the viscosity cap: steady at 1e4 eta_s, oscillating at 1e5
    and 1e6 eta_s (mean speed 0.19 → 0.12 m/s). The jammed layers are 1–3 cells thick at every resolution:
    the local model has no length scale.
  - With a regularisation (f_hat from the stress averaged over a length ell): a clean periodic relaxation
    oscillation (sawtooth: slow acceleration, sudden stop). ell = 2 mm: 4.0 Hz, mean 0.09 m/s, swinging
    0.02 ↔ 0.18 m/s, identical at R/dx = 20, 40 and 60 (mean 0.091 / 0.089 / 0.089 m/s), for dt/2, for a longer window and for cap 1e5 vs 1e6.
    For ell = 1–4 mm: 3.7–4.7 Hz, mean 0.085–0.13 m/s. Without the symmetry plane: 5.8 Hz, smaller swing
    (the jammed band alternates between the two sides). Then also rho_b = 2000 oscillates (phi = 0.458, 4.3 Hz).
    ell is a numerical choice here, not a measured property of cornstarch, and ell → 0 does NOT recover the
    unregularised runs (mean speed 0.09 vs 0.19 m/s): the local model is a different, ill-posed limit.
  - Mechanism (2D, our reading of the f snapshots): a jammed (f → 1) band grows from the sides of the cylinder
    to the channel walls and brakes the cylinder almost to rest; the stress then drops, f relaxes and the band is
    carried into the wake. The walls are part of the mechanism. Without ell, lighter cylinders (rho_b ≤ 2300) and
    phi ≤ 0.455 settle steadily (velocity fluctuations ≤ 1–2 cm/s, from the wake); with ell = 2 mm, phi = 0.455
    is still steady, but rho_b = 2000 oscillates at phi = 0.458.
  - Frequencies 2–6 Hz (rising with rho_b): the scale of the 0D Richards-type model (2–3.5 Hz), not of the
    experiment (40–47 Hz, von Kann et al. 2013, a 3D sphere). Mean speeds 0.09–0.20 m/s are below the
    experimental 0.5–0.9 m/s.
- **The collision operator handles the viscosity contrast; the limit is the thin, fast-flowing fluid.**
  TRT runs stably with contrasts 1450–2.5e4 and tau from 0.5017 to 47, because the fast-shearing fluid
  thickens. A Newtonian fluid with the thin viscosity at the same tau blows up. Measured stability limit:
  cell Reynolds number U dx / nu_thin ≲ 10, independent of the contrast. This corrects our earlier assessment
  in `methods-for-ball-oscillations.md` ("viscosity contrasts of 10^3 or more make it inaccurate or unstable").
- **(B) LBM–DEM: not feasible for the oscillation question on this machine** *(assessment, desk estimate)*.
  A ball of 10 particle radii is cheap (1.4e8 nodes, 13 GB, under an hour of fluid time on this GPU in 3D),
  but at that size Richards' condition
  epsilon < 2e-5 forces an onset particle Stokes number St* ≈ 200: inertial particles, not the overdamped
  frictional suspension of the WC picture. Overdamped particles (St* ≲ 1) need a ball of ≳ 150–300 particle
  radii: about 1e9 particles and 1e12 lattice nodes in 3D (impossible), or 2e6–4e6 disks and 2e8–4e8 nodes in
  2D (fits one 24 GB GPU only at the low end, about 1–6 h of run time, but needs a GPU LBM–DEM code with
  lubrication and the critical-load model that we do not have, and 2D disks are not 3D cornstarch).

## Part A: surrogate LBM

### Model and numerics

Wyart–Cates with time-dependent friction (Richards et al. 2019, Eqs. 1–3, 11), SI units:

    eta(f)   = eta_s (1 - x)^-2,  x = min(phi / phi_J(f), x_cap),  phi_J(f) = phi_m f + phi_0 (1 - f)
    f_hat(s) = exp(-(sigma*/s)^beta),  s = eta(f) gdot,  gdot = sqrt(2 D:D)
    df/dt + u . grad f = -(gdot/gamma0 + 1/t_r) (f - f_hat)

Cornstarch fit of Richards et al.: phi_m = 0.457, phi_0 = 0.546, sigma* = 5.1 Pa, beta = 0.94, gamma0 = 0.1,
t_r = 0.24 s, eta_s = 1e-3 Pa s; rho = 1600 kg/m^3. At phi = 0.455 < phi_m the viscosity is bounded:
eta(f = 0) = 36 eta_s, eta(f = 1) = 5.2e4 eta_s (the cap is not needed). For phi > phi_m the suspension
shear-jams at f > (phi_0 − phi)/(phi_0 − phi_m) (0.98 at phi = 0.458) and the cap eta_max sets the
viscosity of the jammed fluid (default 1e5 eta_s; tested 1e4 and 1e6).

- Lattice: D2Q9, TRT collision (Lambda = 3/16), tau_plus(x, t) = 1/2 + 3 nu(eta(f)) dt/dx^2. Because f is a
  state variable, tau is explicit (no implicit loop). gdot comes from the non-equilibrium second moment.
- f: finite-volume advection (MUSCL, minmod) on the lattice nodes, then the exact exponential relaxation
  over one step.
- Optional regularisation (`--ell`): f_hat uses the stress smoothed over a length ell (explicit diffusion
  passes inside the fluid). *(assumption: a numerical regularisation of the length-scale-free model; the
  physical length is a few grains, ~10–50 µm, far below dx = 0.5–1 mm.)*
- Cylinder: rigid, vertical motion only, moving bounce-back without interior fluid (Ladd 1994 rule, covering
  and uncovering of nodes as in Aidun et al. 1998). Gravity acts only on the cylinder (net weight
  (rho_b − rho) pi R^2 g); its inertia is the full rho_b pi R^2; the added mass comes from the fluid.
- **Coupling (added-mass stability).** The part of the bounce-back force that depends on the cylinder
  velocity U is linear and instantaneous, F = F0 − K U. We treat it implicitly: (M + K) U_new = M U + F0 + W.
  Stable for rho_b/rho = 1.125–4.9 in all runs, without interior fluid or virtual mass (the code's
  virtual-mass option was never needed). Why not Ladd's interior fluid: it adds the interior fluid's
  inertia to the body; correcting for it (M_s − rho V) is explicitly unstable for rho_b < 2 rho
  *(assessment, from the one-step lag of the interior force)*.
- **Frame and boundaries.** Lab frame with a moving window, 18 R high (the grid shifts one row when the
  cylinder has moved one node). Bottom: wall at rest (fluid ahead at rest, closed container); top: open,
  rho = 1. Start: all at rest, f = 0. Option `--half`: half channel with a symmetry plane on the axis
  (forbids asymmetric vortex shedding; the planar analogue of an axisymmetric computation).
- **Time step: Mach limit, not viscosity.** u_ref = 2 m/s maps to lattice velocity 0.05:
  dt = 2.5e-5 s at R/dx = 20 (dx = 1 mm), 1.25e-5 s at R/dx = 40. The physical sound speed is then
  23 m/s (46 m/s), the observed Mach number ≤ 0.04 and density variations ≤ ±0.6 %.
- GPU version: the same algorithm in Taichi (Vulkan, f64, one kernel launch per step) on the RX 7900 XTX.
  CPU (numba) and GPU give the same Newtonian results; the WC runs were done on the GPU.

### Validation

| Test | Result |
|---|---|
| Schäfer–Turek 2D-1 (Re = 20), D/dx = 20 | C_D = 5.657 (+1.39 %), C_L = 0.01064 (+0.2 %), Δp = 0.1169 (−0.50 %) |
| same, D/dx = 40 | C_D = 5.616 (+0.66 %), C_L = 0.01080 (+1.7 %), Δp = 0.1174 (−0.10 %) |
| same, D/dx = 80 | C_D = 5.603 (+0.43 %), C_L = 0.01024 (−3.6 %), Δp = 0.1178 (+0.22 %) |
| Settling cylinder, Newtonian (eta = 10 Pa s, Re = 0.09), vs Faxén's wall-corrected Stokes drag F/(mu U) = 35.3 at R/h = 1/3 | U = 0.0139 m/s vs 0.01397 m/s (−0.5 %); identical with the half channel + symmetry plane |
| CPU (numba) vs GPU (Taichi) version, WC run rho_b = 2600, phi = 0.458, first 0.3 s | U and max f agree within 0.3 % |
| Plug-core channel flow, sharp viscosity jump, contrast 1–1e5, tau_lo = 0.503–0.6, tau_hi up to 1e4 | relative L2 error ≤ 3e-8 (TRT with Lambda = 3/16 is exact for piecewise-parabolic steady profiles, so this tests the interface treatment, not the dynamics) |

Reference values: John (2004) / featflow, C_D = 5.5795, C_L = 0.010619, Δp = 0.11752. The drag converges
roughly first order (staircase bounce-back). The lift is small and noisy (±4 %).

### Question 1: viscosity contrast and time step

| quantity | R/dx = 20 | R/dx = 40 |
|---|---|---|
| dt (Mach limit, 2 m/s → 0.05) | 2.5e-5 s | 1.25e-5 s |
| tau, thin fluid (36 eta_s, phi = 0.455) | 0.5017 | 0.5034 |
| tau, f = 1 at phi = 0.455 (5.2e4 eta_s, contrast 1450) | 2.9 | 5.4 |
| tau, cap 1e5 eta_s (phi = 0.458, contrast 2480) | 5.2 | 9.9 |
| tau, cap 1e6 eta_s (contrast 2.5e4) | 47 | 94 (not run) |

- dt = (tau − 1/2) dx^2/(3 nu) is not a free choice here: the Mach limit fixes dt, so the contrast maps
  directly to tau_max − 1/2 = C (tau_min − 1/2). Refining in acoustic scaling (dt ∝ dx) raises tau_min − 1/2 ∝ 1/dx.
- **Large tau is harmless.** Steady accuracy holds up to tau = 1e4 (plug-core test). In the dynamic map
  (`validate_viscosity_contrast.py`: flow past a cylinder with a thick shell of tau_hi = 1.5–30.5, contrast
  1000) the stability limit is the same as without the shell. In the settling runs tau up to 47 (cap 1e6) was
  stable and gave the same qualitative behaviour.
- **Small tau in fast thin fluid is the limit.** Dynamic map: stable for Re_cell = U dx/nu_thin ≤ 7.5–10,
  unstable for Re_cell ≥ 15, with or without the thick shell. Settling runs agree: a Newtonian fluid with the
  thin viscosity blew up at U ≈ 0.4 m/s at dx = 1 mm (Re_cell ≈ 18), and runs stably at dx = 0.5 mm
  (U = 0.296 m/s, Re_cell ≈ 6.6). All WC runs at the same tau_min were stable, because the regions of fast
  shear thicken. So the contrast WC can handle depends on eta(f = 0), not on eta_max: a lower volume fraction
  (e.g. phi = 0.40: eta(f = 0) = 14 eta_s) needs about 2.5 × finer dx for the same flow *(assessment)*.
  (Part of the instability in the dynamic map may come from our simple equilibrium outlet *(assessment)*.)

### Question 2: oscillations

Velocity statistics after the first second. "drops/s": number of velocity drops deeper than 0.05 m/s per
second; "cv": scatter of the intervals between drops (0 = periodic). All half channel + symmetry plane,
R/dx = 20, T = 4 s, rho_b = 2600, phi = 0.458, cap 1e5, unless stated.

| run | U mean (m/s) | rms | peak-to-peak | drops/s | cv | spectral peak (Hz) |
|---|---|---|---|---|---|---|
| **baseline (ell = 0)** | 0.193 | 0.046 | 0.20 | 2.7 | 0.15 | 3.0 |
| T = 12 s | 0.185 | 0.054 | 0.27 | 2.7 | 0.46 | 2.7 |
| R/dx = 40 (dt/2) | 0.190 | 0.049 | 0.20 | 2.0 | 0.26 | 3.3 |
| dt/2 (u_ref 4, Ma/2) | 0.203 | 0.046 | 0.20 | 3.0 | 0.20 | 3.7 |
| dt × 2 (u_ref 1, Ma × 2) | 0.188 | 0.046 | 0.22 | 2.7 | 0.27 | 3.3 |
| window 30 R, cylinder 10 R above the bottom | 0.193 | 0.059 | 0.26 | 2.3 | 0.34 | 1.7 |
| TRT Lambda = 1/4 | 0.194 | 0.047 | 0.21 | 3.0 | 0.30 | 3.7 |
| full channel, T = 12 s | 0.201 | 0.031 | 0.18 | 2.6 | 0.32 | 2.3 |
| cap 1e4 eta_s | 0.244 | 0.005 | 0.03 | 0 | – | (steady) |
| cap 1e6 eta_s | 0.119 | 0.066 | 0.28 | 2.0 | 0.43 | 3.3 |
| rho_b = 1800 / 2300 | 0.157 / 0.256 | 0.005 / 0.007 | 0.03 / 0.04 | 0 / 0 | – | (steady) |
| rho_b = 3200 / 4000 / 7800 | 0.188 / 0.183 / 0.204 | 0.043 / 0.045 / 0.041 | 0.18 / 0.23 / 0.16 | 4.0 / 4.7 / 6.0 | 0.25 / 0.11 / 0.15 | 4.7 / 4.3 / 6.0 |
| phi = 0.455 / 0.46 (T = 12) / 0.465 | 0.322 / 0.154 / 0.117 | 0.002 / 0.042 / 0.036 | 0.01 / 0.20 / 0.16 | 0 / 2.9 / 2.0 | – / 0.25 / 0.25 | – / 3.6 / 1.7 |
| **ell = 2 mm** | 0.091 | 0.047 | 0.17 | 4.0 | 0.00 | 4.0 |
| ell = 2 mm, R/dx = 40 | 0.089 | 0.046 | 0.16 | 4.0 | 0.00 | 4.0 |
| ell = 2 mm, R/dx = 60 (T = 3 s) | 0.089 | 0.046 | 0.16 | 4.0 | 0.00 | 4.0 |
| ell = 4 mm | 0.130 | 0.070 | 0.27 | 4.3 | 0.12 | 4.7 |
| ell = 1 mm / R/dx = 40 | 0.092 / 0.085 | 0.050 / 0.047 | 0.16 / 0.14 | 3.3 / 3.7 | 0.02 / 0.01 | 3.7 / 3.7 |
| ell = 3 mm | 0.121 | 0.061 | 0.24 | 4.3 | 0.12 | 4.7 |
| ell = 2 mm, dt/2 (u_ref 4) | 0.091 | 0.047 | 0.16 | 4.0 | 0.00 | 4.0 |
| ell = 2 mm, window 30 R | 0.091 | 0.047 | 0.16 | 4.0 | 0.00 | 4.0 |
| ell = 2 mm, cap 1e4 / 1e6 | 0.195 / 0.087 | 0.012 / 0.065 | 0.04 / 0.24 | 0 / 4.3 | – / 0.07 | (nearly steady) / 4.0 |
| ell = 2 mm, full channel, T = 6 s | 0.092 | 0.020 | 0.07 | 5.8 | 0.00 | 5.8 (sides alternate) |
| ell = 2 mm, phi = 0.455 / 0.46 | 0.271 / 0.078 | 0.017 / 0.059 | 0.06 / 0.20 | 1.7 / 3.3 | 0.33 / 0.00 | (wake, 10 Hz) / 3.3 |
| ell = 2 mm, rho_b = 2000, phi = 0.455 / 0.458 | 0.200 / 0.137 | 0.010 / 0.031 | 0.04 / 0.10 | 0 / 4.3 | – / 0.03 | (wake, 9 Hz) / 4.3 |

(–: no drops, or fewer than two. For the periodic runs the drop rate equals the frequency.)
`settling_key_runs.png` shows the traces of the grid, cap and ell checks side by side.

Case 1 (rho_b = 2000, full channel): steady settling at all phi from 0.450 to 0.465, U = 0.24 → 0.15 m/s,
fluctuations ≤ 2 cm/s from the wake (spectral peaks near 10 Hz = vortex shedding), occasional single
braking events at phi = 0.46. Case 2 (rho_b = 2600) at phi ≤ 0.455: steady, U = 0.29–0.33 m/s.
The thin Newtonian reference (eta = 36 eta_s, rho_b = 2000) settles at 0.30 m/s; thickening slows the
cylinder by about 30 %.

What is robust and what is an artefact (our reading):
- **Robust (numerically):** existence of sustained stop-go oscillations for rho_b ≥ 2600 and phi = 0.458–0.465;
  mean speed (±5 %), rms (±15 %) and drop rate (2–3 /s) under grid, time step (Mach number varied by a factor 4),
  window size, TRT parameter and symmetry plane. The oscillation is not acoustic: halving or doubling the
  sound speed (dt × 2, dt / 2) does not change the frequency, and acoustic modes of the window are ≥ 16 Hz.
- **Model-dependent (not numerical, but not physical either):** the viscosity cap (steady or nearly steady at
  1e4, oscillating at 1e5–1e6; with ell the results for 1e5 and 1e6 agree); the regularisation length (it turns the
  irregular oscillation into a periodic one and halves the mean speed; frequency 3.7–4.7 Hz for ell = 1–4 mm).
  Our finite-volume colleague found the same cap dependence for an axisymmetric sphere.
- **Why ell matters** *(assessment)*: without a length scale the jammed regions are separated by grid-scale layers
  of unjammed fluid, which act as slip layers; the cylinder then settles twice as fast and the bands break
  irregularly. These layers are at the grid scale at every resolution, so the agreement between R/dx = 20 and 40
  for ell = 0 does not prove convergence of the local model.
- **Not resolved:** the jammed layers without ell (1–3 cells at every resolution). Exact frequencies of the
  unregularised runs (broad spectra; the FFT peak jumps between 1.7 and 3.7 Hz between equivalent runs; the drop
  rate is the better measure).
- **2D artefact likely:** the role of the walls (jammed bands bridge cylinder and walls); a 3D sphere has
  more room to go around *(assessment)*.

### Question 3: throughput

Measured on this machine (AMD Ryzen 9 9950X, 8 of 32 threads, shared with two other jobs; AMD RX 7900 XTX),
`benchmark_mlups.py` and the run logs:

| kernel | 4.3e4 nodes | 1.7e5 | 6.9e5 | 2.8e6 |
|---|---|---|---|---|
| CPU numba, D2Q9 TRT stream/collide only | 169 MLUPS | 160 | 59 | 56 |
| CPU numba, full WC step (force, stream/collide, covering, f step) | 76 | 71 | 46 | 45 |
| GPU Taichi (f64, one launch per step), full WC step | 387 | 676 | 976 | 1182 |

- The CPU numbers depend on the load of the machine: the same kernel gave 312 MLUPS in the Schäfer–Turek run at
  3.6e4 nodes. Large grids are memory-bound (~56 MLUPS with 8 threads).
- The GPU is limited by launch latency on our small grids (110 µs per step at 4.3e4 nodes); production runs
  (with host reads for diagnostics every 0.2 ms) reached 40–460 MLUPS.
- Steps per simulated second: 40 000 at R/dx = 20, 80 000 at R/dx = 40 (dt from the Mach limit).
- Wall time per simulated second (GPU, production): R/dx = 20: half channel 5–11 s, full channel 14–22 s;
  R/dx = 40: half 31–36 s, full 44 s; with ell = 2 mm (smoothing passes) about 2× more (21 s and 67 s).
  CPU: about 23 s per simulated second for the full channel at R/dx = 20 on an idle machine (76 MLUPS),
  54 s measured under load for the half channel. Every run in this note took ≤ 5 minutes.

## Part B: LBM–DEM desk estimate

Reference points (verified in the papers):
- Pradipto & Hayakawa, PRF 6, 033301 (2021), arXiv:2005.02719: 3D LBM–DEM with lubrication corrections and
  frictional contacts (mu = 1); lattice dx = 0.2 a_min; N = 2000 particles (N = 1200 for the phase diagrams
  "due to the limitation of our computational resources"); bidisperse a_max = 1.2 a_min; impactor radius
  4.5 a_min (3.75 a_min for N = 1200), density 4 rho_f; box 8 × 8 × 4 impactor radii; particles density-matched.
- Pradipto & Hayakawa, Soft Matter 16, 945 (2020), arXiv:1904.02929: D3Q19, dx = 0.24 a_min, lubrication
  cutoff 0.01 a_min, linear spring–dashpot contacts, **LBM step tied to the contact time,
  dt_LB = 0.6 sqrt(m0/k_n)**, N = 450, finite-size effects checked "for N ≥ 300" because of computational limits.
- Richards et al. (2019): oscillations need phi_DST < phi < phi_m and epsilon = t_c/t_i < 2e-5, with
  t_c = gamma0 eta_s/sigma*.
- FluidX3D (optimised GPU LBM): 3665 MLUPS on an RX 7900 XTX (D3Q19, FP32), 93 bytes per cell.

Estimate (`estimate_lbm_dem_cost.py`; all scalings below are *assumptions* with order-one factors unchecked):
- Container 6 × 30 ball radii (6 × 6 × 30 in 3D), dx = 0.2 a, phi = 0.55 (3D) or area fraction 0.80 (2D).
- Ball inertial time t_i = m/(6 pi eta_s a_I) = (2/9) rho_b a_I^2/eta_s, so
  epsilon = 4.5 gamma0 (rho/rho_b)(a/a_I)^2 / St*, with the onset Stokes number St* = rho a^2 sigma*/eta_s^2.
  For epsilon = 1e-5, rho_b = 2 rho: St* = 2.25e4 (a/a_I)^2. (Real cornstarch: a ≈ 7 µm, St* ≈ 0.4,
  a_I/a ≈ 3000, epsilon ≈ 1e-7.)
- Period P ≈ 1e-3 t_i (0D model: 0.15–0.3 s against t_i = 265 s; our 2D runs: P/t_i ≈ 4e-3).
  LBM step with tau = 1: dt_LB = dx^2/(6 nu) = 0.067 St* t_c; at least 10 steps per t_c.
- Contact stiffness for ≤ 1 % overlap at 10 sigma*: k_n = 1000 sigma* a; then one DEM step per LBM step suffices
  for St* ≲ 30 (as in Pradipto & Hayakawa, dt_LB = 0.6 sqrt(m/k_n)).

Wall time = fluid (nodes × steps / throughput) + DEM (5e8 particle-steps/s on the GPU, *assumption*); "ours" uses the
measured 1.18 GLUPS (2D; 3D scaled by 9/19), "FluidX3D-class" 3.7 GLUPS (3D; 2D scaled by 19/9).

| dim | a_I/a | St* needed | overdamped? | lattice nodes | particles | memory (FP32) | steps/period | wall time, 10 periods (ours / FluidX3D-class) |
|---|---|---|---|---|---|---|---|---|
| 3D | 4.5 (P&H) | 1100 | no | 1.2e7 | 1.3e4 | 1.1 GB | 1000 | 0.06 h / 0.01 h |
| 3D | 10 | 225 | no | 1.4e8 | 1.4e5 | 13 GB | 1000 | 0.7 h / 0.1 h |
| 3D | 100 | 2.3 | borderline | 1.4e11 | 1.4e8 | 1.3e4 GB | 1000 | 0.7 h / 0.1 h0 |
| 3D | 300 | 0.25 | yes | 3.6e12 | 3.8e9 | 3.4e5 GB | 6000 | 1e5 h / 2e4 h |
| 2D | 10 | 225 | no | 4.5e5 | 4.6e3 | 0.04 GB | 1000 | < 1 min |
| 2D | 200 | 0.56 | yes | 1.8e8 | 1.8e6 | 17 GB | 2700 | 1.2 h / 0.2 h |
| 2D | 300 | 0.25 | yes | 4.1e8 | 4.1e6 | 37 GB | 6000 | 6 h / 1 h (memory > 24 GB) |

Reading:
- The wall time is never the problem at small ball sizes; the physics is. A ball of 10 particle radii that
  meets epsilon < 2e-5 needs St* ≈ 200: particle inertia dominates at the onset stress, so the suspension is
  not in the overdamped, lubrication + friction regime of the WC model *(assessment)*.
- Overdamped particles need a_I/a ≳ 150–300. In 3D that is 1e9 particles and 1e12 nodes: 4–5 orders of
  magnitude beyond one GPU in memory. In 2D (disks, D2Q9) a_I/a ≈ 200 fits 17 GB and runs in hours, but 2D disk
  suspensions jam and thicken differently (area fraction ~0.8), and a GPU LBM–DEM code with lubrication and the
  critical-load model would have to be written first.
- An alternative is to relax epsilon: make the ball much denser than physical (rho_b/rho ~ 20–100, epsilon ∝
  rho/rho_b). That brings a_I/a down by sqrt(10–50) ≈ 3–7, still ≳ 50–100 in 3D *(assessment)*.
- Assumptions with the largest uncertainty: P/t_i (a factor 4 between our 2D runs and the 0D model), the
  order-one factor in t_i (Stokes drag of the solvent), and the "overdamped" threshold St* ≲ 1.

## Sources

- Richards, Royer, Liebchen, Guy, Poon, "Competing time scales lead to oscillations in shear-thickening
  suspensions", PRL 123, 038004 (2019), https://doi.org/10.1103/PhysRevLett.123.038004: Eqs. 1–3, 8, 11, epsilon_c = 2e-5, cornstarch parameters.
- Wyart & Cates, "Discontinuous shear thickening without inertia in dense non-Brownian suspensions",
  PRL 112, 098302 (2014). https://doi.org/10.1103/PhysRevLett.112.098302
- von Kann, Snoeijer, van der Meer, "Velocity oscillations and stop-go cycles: the trajectory of an object
  settling in a cornstarch suspension", PRE 87, 042301 (2013), https://doi.org/10.1103/PhysRevE.87.042301: Fig. 6 frequencies and amplitudes.
- Pradipto & Hayakawa, "Impact-induced hardening in dense frictional suspensions", PRF 6, 033301 (2021).
  https://arxiv.org/abs/2005.02719 (read: setup Sec. II.B, Appendix A).
- Pradipto & Hayakawa, "Simulation of dense non-Brownian suspensions with the lattice Boltzmann method:
  shear jammed and fragile states", Soft Matter 16, 945 (2020). https://arxiv.org/abs/1904.02929
  (read: Sec. 2, Appendix A: dx = 0.24 a_min, dt = 0.6 sqrt(m0/k_n), delta = 0.01 a_min).
- FluidX3D README, single-GPU benchmark table and memory per cell. https://github.com/ProjectPhysX/FluidX3D
- Schäfer & Turek, "Benchmark computations of laminar flow around a cylinder" (1996), test 2D-1; reference
  values of John (2004), as tabulated on the FEATFLOW "DFG benchmark 2D-1" page.
  *(Values cited from memory, not re-fetched for this note.)*
- Ladd, J. Fluid Mech. 271, 285 and 311 (1994) (moving bounce-back, momentum exchange); Aidun, Lu & Ding,
  J. Fluid Mech. 373, 287 (1998) (no interior fluid, covering/uncovering); Ginzburg et al. (TRT, magic
  parameter 3/16 and 1/4); Faxén's formula for a cylinder between plane walls (Happel & Brenner, Low Reynolds
  number hydrodynamics). *(Standard references, cited from memory, not re-read for this note.)*
