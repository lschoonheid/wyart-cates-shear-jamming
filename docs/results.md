# Results: oscillating settling ball in a shear-thickening suspension (2026-12-14)

Goal: proof-of-concept simulations that replicate the velocity oscillations of a ball settling in
cornstarch (von Kann et al., PRE 87, 042301, 2013), with three methods: (1) a continuum model with finite volume /
finite element, (2) a particle simulation with a lattice Boltzmann fluid (LBM–DEM), (3) a "surrogate" lattice Boltzmann
model whose collision operator carries the Wyart–Cates jamming viscosity. Refinement priority: physical correctness first.

**Status: all three methods reproduce sustained oscillations of the settling body**, with the same mechanism
(frictional contacts build up in front of the moving body, the drag rises, the body slows, the contacts relax).
None reproduces the experimental frequency (40–47 Hz) or speed (0.5–0.9 m/s): the models give 1–5 Hz and 0.03–0.3 m/s.
That mismatch was already predicted by the 0D model of Richards et al. type, so it is a property of the model, not of
the numerics; no plausible value of gamma0 (which sets the period) closes it, so physics is missing (see the end).

Background (all methods): Wyart–Cates (WC) with the time-dependent frictional fraction f of Richards et al., PRL 2019, Eq. 11;
cornstarch fit phi_m = 0.457, phi_0 = 0.546, sigma* = 5.1 Pa, beta = 0.94, gamma0 = 0.1, t_r = 0.24 s.
A 0D stability map (`experiments/wyart-cates/oscillations/stability_map.py`) shows the steady settling state is unstable
only in a narrow window near phi_m, and its limit cycles have 2–4 Hz.

## 1. Continuum: finite volume (lead) and finite element (cross-check)

Code: `experiments/wyart-cates/2d-fv/` (README, `pinned/README.md`), `experiments/wyart-cates/2d-fem/`, `docs/fem-continuum.md`.

- **Model:** incompressible Navier–Stokes + WC viscosity + transported f + rigid ball, axisymmetric (sphere in a cylinder)
  or planar, in the ball frame; the ball equation is coupled implicitly (added mass > buoyancy-corrected mass).
  FV: staggered grid, penalised ball, implicit viscosity, sparse direct solve. FEM: body-fitted gmsh mesh, Taylor–Hood P2–P1, SUPG.
- **Validation:** Stokes drag vs Haberman–Sayre: FV +0.1 % (h = 1.25 mm, calibrated mask), FEM < 0.1 %.
  High-Re drag: FV overestimates it by ~20 % at Re ~ 900 (h = 2.5 mm), ~6.5 % / ~1 % at Re ~ 180 (h = 2.5 / 1.25 mm).
- **Main result (pinned, FV v2):** with Richards' own solvent (eta_s = 6 mPa s; the fit was made with it), phi = 0.46,
  ball R = 2 cm, mu = 50 g, container radius 6 cm: sustained stop-go oscillation, U between ~0.025 and 0.12 m/s,
  mean 0.071 m/s, p2p 0.106 m/s, 3.8 Hz (`2d-fv/pinned/es6_h1.25_phi0.460_mu0.05.png`).
  FEM, same case: mean 0.073, p2p 0.100, 3.8 Hz (fine mesh: 0.069 / 0.096 / 3.6 Hz; FV h = 0.625 mm: 0.067 / 0.103 / 3.2–3.4 Hz).
  mu = 20 g: FEM 3.7 Hz / 0.097 / 0.053, FV 3.7 Hz / 0.107 / 0.052. With ell = 2 mm (stress form): FEM 4.6 Hz / 0.025 / 0.021,
  FV 4.1–4.4 Hz / 0.03 / 0.03.
- **Convergence:** amplitude converged (p2p 0.096 / 0.106 / 0.103 m/s at h = 2.5 / 1.25 / 0.625 mm), mean nearly
  (0.082 / 0.071 / 0.067), frequency still drifts down ~10–15 % per halving (4.2 / 3.8 / 3.2–3.4 Hz); the FEM fine mesh
  shows the same drift (mu = 20 g: 3.7 -> 3.2 Hz). Time step halved: unchanged. Viscosity cap 1e4–1e7 eta_s: frequency
  4.2–4.5 Hz (mean speed depends on the cap). Domain length doubled: unchanged. Node-viscosity averaging: unchanged.
- **Regime:** phi = 0.450, 0.455 steady; 0.458–0.47 oscillate. gamma0 sets the period (gamma0 = 0.01 / 0.02 / 0.05 / 0.1 / 0.2 ->
  9.4 / 7.9 / 5.4 / 4.2 / 3.1 Hz, f ~ gamma0^-0.37); t_r does not (0.12 / 0.24 / 0.48 s -> 4.35 / 4.2 / 4.1 Hz).
  Extrapolated, 40 Hz would need gamma0 ~ 2e-4 (contacts forming over a strain of 0.02 %), far below Richards' O(0.1):
  gamma0 alone cannot explain the experimental frequency.
- **Mass dependence vs experiment:** frequency nearly independent of the ball mass (3.7–4.4 Hz for mu = 10–200 g; experiment:
  −20 % for 2x mass) and amplitude growing with mass up to ~50 g, as in the experiment; but the model oscillates already at
  10 g (experiment: only above ~47 g) and its mean speed does not grow with mass (experiment: 0.5 -> 0.9 m/s).
- **Walls:** the jammed band reaches the container wall in the 6 cm container. With the nonlocal length ell = 2 mm
  (f_hat from the stress smoothed over ell), the oscillation also exists without wall contact (axisymmetric 15 cm container:
  1.7 / 1.6 Hz at h = 2.5 / 1.25 mm, 8 sustained cycles after a slow Hopf-like onset; planar 15 / 25 cm channel: 4.2 Hz) — see
  `2d-fv/pinned/README.md` v4. ell = 1 mm (axisymmetric, 6 cm container): 3.7 / 3.4 Hz at h = 1.25 / 0.625 mm, close to ell = 2 mm (4.1–4.4 Hz).
  ell = 1 mm in the 15 cm container (h = 1.25 mm, 4 s, `es6_ell1_Rc0.15_h1.25_phi0.460_mu0.05`): no sustained cycle within
  4 s — nearly steady at ~0.145 m/s with slow wobbles (p2p 0.009 / 0.015 / 0.031 m/s in seconds 2 / 3 / 4, one braking event at
  3.2 s); the jammed region (|r| < ~8 cm) stays clear of the wall. Possibly a slow onset as at ell = 2 mm, but unproven
  (`2d-fv/pinned/es6_ell1_Rc0.15_h1.25_phi0.460_mu0.05.png`).
- **Earlier, superseded (v1):** with eta_s = 1 mPa s (water) the oscillation exists but is not robust in FV
  (cap and grid dependent; Re ~ 700 boundary layers unresolved). FEM is much less cap-sensitive there (oscillates at
  cap 1e5–1e8) but mesh-converged only to ~30 %.

## 2. Surrogate lattice Boltzmann (WC viscosity in the collision operator)

Code: `experiments/wyart-cates/2d-lbm/` (README, `pinned/README.md`), `docs/lbm-feasibility.md`.

- **Model:** D2Q9 TRT, local relaxation time from eta(f), f transported (MUSCL) and relaxed exactly; planar cylinder
  (R = 2 cm, 12 cm channel), lab frame with a moving window, moving bounce-back, implicit added-mass coupling;
  Taichi on the AMD RX 7900 XTX (400–1200 MLUPS) and numba on the CPU.
- **Validation:** Schaefer–Turek 2D-1 C_D within 1.4 / 0.66 / 0.43 % (D/dx = 20 / 40 / 80); Faxen Stokes settling −0.5 %.
- **Feasibility answer:** the collision operator handles viscosity contrasts up to 2.5e4 (tau 0.5017–47); the limit is
  the cell Reynolds number of the thin fluid, not the contrast. The time step is fixed by the Mach number.
- **Results (phi = 0.458, rho_b = 2600, eta_s = 1 mPa s):** without regularisation: sustained irregular stop-go (2–3.7 Hz),
  cap dependent. With ell = 2 mm: clean sawtooth limit cycle, 4.0 Hz, identical at R/dx = 20 / 40 / 60.
  **Finite volume reproduces this case** (planar FV, ell = 2 mm, h = 2.0 / 1.0 mm: 3.57 / 3.81 Hz, mean 0.110 / 0.109 m/s;
  LBM 4.0 Hz, ~0.09 m/s): two independent codes agree once the problem is well posed (`2d-fv/pinned/README.md` v3).
- **ell -> 0 (lead's GPU runs):** ell = 0.5 mm (R/dx = 80) and 0.25 mm (R/dx = 160) give the same limit cycle: period ~0.87 s
  (1.15 Hz), mean 0.08 m/s, swing 0.04 <-> 0.155 m/s: the model converges, to a slower cycle than at ell = 2 mm, with thin
  jammed arches anchored at the channel walls. In wider channels (half-width 15 cm) this small-ell cycle disappears
  (weak irregular fluctuations, rms 5 % over 8 s; nearly steady for a heavier cylinder): in the small-ell regime the large
  cycle is wall-anchored. The small-ell model has the same phi window as the others (phi = 0.455 steady, 0.458 and 0.46
  oscillate; phi = 0.465: mean 0.035, p2p 0.088 m/s; a lighter cylinder, rho_b = 2000: mean 0.144, p2p 0.20 m/s, slower
  cycle ~0.7 Hz), and halving the Mach number changes its cycle by < 2 % (mean 0.082 vs 0.080 m/s, p2p 0.123 vs 0.121 m/s).

## 3. LBM–DEM particle simulation

Code: `experiments/wyart-cates/2d-lbm-dem/` (README), `docs/lbm-dem-poc.md`.

- **Model:** 2D D2Q9 LBM (partially saturated cells) + DEM disks with the critical-load model (repulsion, regularised
  lubrication, Coulomb friction mu = 1 above the repulsion), ~1600 bidisperse disks, intruder 8 a in an 80 a x 120 a box;
  fluid on the GPU, DEM on the CPU (6000 t0 in 20–25 min).
- **Validation:** single-disk drag within 5–7 % of Hasimoto; jamming fractions 0.817 (mu = 0) and 0.736 (mu = 1);
  frictional contacts appear above the repulsion scale; 5x change of time scales changes U by <= 7 %.
- **Result:** with friction, near the frictional shear-jamming fraction (phi = 0.80, phi_m ~ 0.81 here), a heavy intruder
  oscillates for the whole run (~15 cycles, peak-to-trough ~70 % of the mean; quasi-periodic and noisy, not a clean limit
  cycle); at phi = 0.81–0.82 stop-go (the speed drops to ~0 repeatedly, irregular period). **With mu = 0 the same
  runs settle steadily** (std/U = 1 %), also at matched speed. Verified figures: `2d-lbm-dem/pinned/` (README there). Contacts lag the speed by ~70–90 t0 (delayed feedback).
  Period unchanged with 4x stiffer contacts, ~ sqrt(intruder mass); a second packing agrees within ~10 %.
- **Caveat:** the scale separation (epsilon) is far from the experiment and compensated by an unphysically dense
  intruder (1000 rho_f); 2D, small periodic box; no mapping to Hz possible without a calibrated sigma* and grain size.

## Physical-correctness summary (what is solid, what is not)

Solid:
- The oscillation needs frictional jamming: phi just above phi_m (continuum), friction mu > 0 (particles; mu = 0 is steady).
- Three discretisations of the continuum model (FV, FEM, LBM) agree where they were compared on the same case
  (FV–FEM: eta_s = 6 mPa s axisymmetric, within ~5 %; FV–LBM: planar with ell = 2 mm, ~5 % in frequency).
- Amplitude and mean speed are grid-converged; time step, domain length, node averaging do not matter.
- The period is set by the strain scale gamma0 of contact formation (continuum) / a strain-controlled force build-up
  (particles, period independent of contact stiffness), not by t_r, contact elasticity or acoustics.

Not settled:
- The frequency in the local WC model still drifts with resolution (~10–15 % per halving of h), and with ell it depends
  on the regime (ell >= 1 mm: ~4 Hz; ell -> 0: ~1.15 Hz in the planar LBM case). The local model has no length scale, so
  its jammed bands shrink to the grid; the physical nonlocal length (~0.1 mm for cornstarch) is in the small-ell regime.
- Confinement: at ell = 2 mm oscillations exist without wall contact; in the converged small-ell planar limit the large cycle
  needs the walls. Axisymmetric, ell = 1 mm, 15 cm container: only slowly growing wobbles in 4 s (no sustained cycle); ell <= 0.5 mm
  axisymmetric was not reachable on the CPU.
- No method reaches the experiment's 40–47 Hz / 0.5–0.9 m/s. The continuum frequency scales ~ gamma0^-0.37, so ~40 Hz would need
  gamma0 ~ 2e-4, implausibly small; missing physics is more likely (pore pressure / dilatancy: the two-phase Darcy coupling of
  Baumgarten & Kamrin; the cornstarch-specific relaxation; 3D particle effects).
- The LBM–DEM result is qualitative (2D, dense intruder, small box).

## Suggested next steps (in order of physical importance)

1. Add pore-pressure / dilatancy coupling (two-phase Darcy, Baumgarten & Kamrin) to the FV solver: the most likely missing
   physics for the 10x frequency gap and for the missing mass threshold.
2. Settle the confinement question at a realistic nonlocal length: axisymmetric ell <= 0.5 mm in a wide container. Needs
   a GPU (or much faster) axisymmetric solver; the CPU FV code takes ~1300 s wall per simulated second at h = 1.25 mm.
3. Run the ell = 1 mm, 15 cm container case longer (8 s) to see whether the slow wobbles grow into a cycle.
4. LBM–DEM: 3D or a larger box with a lighter intruder, to approach the experiment's scale separation.

## Where to look first

- `experiments/wyart-cates/2d-fv/pinned/README.md` (FV v1–v4 with all sensitivity tables) and its PNGs.
- `experiments/wyart-cates/2d-lbm/pinned/README.md` and `settling_key_runs.png`.
- `docs/fem-continuum.md`, `docs/lbm-feasibility.md`, `docs/lbm-dem-poc.md`.
