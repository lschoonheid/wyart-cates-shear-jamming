# FEM cross-check of the continuum model: a ball settling in a Wyart–Cates suspension

Written 2026-12-14 (overnight, autonomous run). Code: `experiments/wyart-cates/2d-fem/`.
Compared with the finite-volume (FV) solver in `experiments/wyart-cates/2d-fv/`.

## Summary (06:15; runs still going: extra-fine mesh, fine mesh at η_s = 6 mPa s, η_s = 6 mPa s at μ = 50 g and at φ = 0.455, cap 1e8, ℓ = 2.5 mm)

- **Validation.** The Newtonian Stokes drag (η = 10 Pa s, U = 0.01 m/s) is within 0.1 % of Haberman–Sayre (K = 2.697) on all meshes,
  from 2296 to 11 878 triangles (`validate_stokes_drag.json`). Target: < 2 %.
- **Newtonian settling, FEM vs FV** (`newtonian_settling_check.py`; η = 0.0403 Pa s = η(f = 0) at φ = 0.46, μ = 20 g, Re ≈ 900).
  FEM terminal U = 0.581 m/s on both meshes (they agree to 0.1 %). FV gives 0.462 (h = 2.5 mm) and 0.507 (h = 1.25 mm): first-order
  convergence towards the FEM value. **At these Reynolds numbers FV at h = 2.5 mm overestimates the drag by about 20 %.**
- **The oscillation at φ = 0.46 survives in the body-fitted solver.** η_s = 1 mPa s, μ = 20 g, cap 1e5: irregular oscillation,
  mean 0.249 m/s, p2p 0.099 m/s, about 9 Hz (FV: 0.285 / 0.052 / 7.0 Hz at h = 2.5 mm, 0.274 / 0.016 / 6.1 Hz at h = 1.25 mm).
- **Cap.** FEM: 1e4 steady (0.269 m/s); 1e5, 1e6 and 1e7 all oscillate at 7–9 Hz, with p2p 0.10–0.13 m/s and mean 0.24–0.25 m/s.
  This is much less cap-sensitive than FV (7, 4.6 and 2.4 Hz).
- **Time step.** 0.25 ms vs 0.5 ms: the same statistics within 5–15 %. The oscillation is irregular, so only its statistics converge.
- **Mesh.** Cap 1e5, window 1–2 s: 0.246 / 0.101 / 8.5 Hz (5037 triangles) → 0.255 / 0.074 / 6.8 Hz (8718).
  Cap 1e6: 0.245 / 0.107 / 6.5 Hz → 0.231 / 0.148 / ~5–5.5 Hz. In both, a clean sawtooth limit cycle persists on refinement.
  The amplitude and frequency are converged only to about 30 %. Extra-fine run (17 483 triangles): in progress.
- **Steady cases.** φ = 0.450 and 0.455 settle steadily (p2p < 2.5 mm/s in the second half). At φ = 0.455, μ = 20 g the mesh-converged
  U is 0.32 m/s (0.324 → 0.317 on refinement); FV gives 0.368.
- **FEM vs FV mean speeds.** In all WC cases the FEM mean U is 6–20 % below FV h = 2.5 mm, although FEM has 20 % *less* Newtonian drag.
  The resolved boundary layer thus thickens much more than the FV staircase.
- **ℓ = 5 mm (old variant: f̂ itself smoothed, in the fluid only):** steady, 0.545 m/s. FV gives 0.461 at h = 2.5 mm and 0.501 at ℓ = 2.5 mm, h = 1.25 mm, both approaching the FEM value.
- **η_s = 6 mPa s** (Richards' solvent), φ = 0.46, μ = 20 g: large, slow, regular oscillation, mean 0.097 m/s, p2p 0.053 m/s (55 %), 3.7 Hz.
  A frictional band reaches from the ball to the container wall. The fine-mesh check is in progress (2 s done: U stays around 0.08–0.10 m/s).

| φ | μ (g) | FEM mean U | FEM p2p | FEM f (Hz) | FV h=2.5 mean | p2p | f (Hz) |
|---|---|---|---|---|---|---|---|
| 0.450 | 20 | 0.391 | 0.0018 | – | 0.415 | 0.0005 | – |
| 0.450 | 50 | 0.539 | 0.0024 | – | 0.608 | 0.0002 | – |
| 0.455 | 20 | 0.324 | 0.019 (transient, steady after 2 s) | – | 0.368 | 0.0004 | – |
| 0.455 | 50 | 0.398 | 0.0021 | – | 0.500 | 0.0038 | – |
| 0.460 | 20 | 0.249 | 0.099 | 9.0 | 0.285 | 0.052 | 7.0 |
| 0.460 | 50 | 0.307 | 0.091 (broadband) | 9.0 | 0.368 | 0.011 | 13.3 |

Statistics over the second half of 3 s runs, on the production mesh 1 / 2 / 4 mm (`compare_fv.py`, `compare_fv.png`).
Run-to-run comparisons: `compare_runs.py` → `mesh_check*.png/json`, `cap_check`, `timestep_check`, `ell_check`.

**Added after hand-back:** η_s = 6 mPa s, φ = 0.46, μ = 50 g, production mesh: mean 0.073 m/s, p2p 0.100 m/s, 3.8 Hz
(FV h = 1.25 mm: 0.071, 0.106, 3.8 Hz). FEM and FV agree.

## Runs queued at hand-back (results appear in `experiments/wyart-cates/2d-fem/runs/`)

Still running: `xfine_phi0.460_mu0.02` (17 483 triangles, about 07:45), `fine_etas6_phi0.460_mu0.02`, `etas6_phi0.460_mu0.05`,
`etas6_phi0.455_mu0.02`. Queued: `cap1e8_phi0.460_mu0.02`, `ell2.5_phi0.460_mu0.02` (stress mode), `fine_etas6_phi0.460_mu0.05`,
`etas6_ell2stress_phi0.460_mu0.05`. Analyse them with `uv run plot_settling.py runs/<name>.json` and
`uv run compare_runs.py --out <name> --window 1 2 runs/<a>.json runs/<b>.json`.
Note: `ell2.5_phi0.460_mu0.02` started after the switch to stress mode.

## Performance

The production mesh has 5037 P2 triangles and 23 222 unknowns. A step takes 0.33 s (one thread; 0.1 s assembly, 0.2 s SuperLU factorisation,
2 × 0.03 s solves), about 10–11 min per simulated second with 4 processes on the shared machine. The fine mesh is about 2.5 times
slower and the extra-fine mesh (80 k unknowns) about 10 times. The LU dominates. An LU reused as a GMRES preconditioner did not pay off.

## Limitations

- The ball is a polygon (straight P2 edges); its volume error is 0.06 %.
- SUPG drops the viscous term from the residual (slightly inconsistent for P2); the Newtonian results did not change with SUPG off.
- The irregular oscillation converges only statistically. The amplitude and frequency at φ = 0.46 are converged in mesh only to about 30 %.
- The ℓ smoothing uses a zero normal gradient on the ball surface; the FV code smooths through the ball cells instead.
- The local WC model makes jammed patches whose size is set by the flow, not by the mesh (several mm, see the snapshots).
  These patches still sit in the sub-mm boundary layer, so they are sensitive to resolution.

## What was built

Axisymmetric finite elements for the same model, frame and boundary conditions as the FV solver
(`2d-fv/ballsolver.py`; model and numerics in the docstring of `2d-fem/femsolver.py`):

- Mesh: gmsh, the half-plane r ≥ 0, z from −8 to +12 cm, r up to 6 cm, minus the half-disk of the ball (R = 2 cm).
  Body-fitted (the ball is a polygon with straight edges), refined on the ball surface (h_ball) and in a box around the ball and its wake (h_near).
  Production mesh 1 / 2 / 4 mm (h_ball / h_near / h_far): 5037 triangles. Fine 0.7 / 1.4 / 3.5 mm: 8718. Extra fine 0.35 / 1.0 / 3.0 mm: 17 483.
- Taylor–Hood P2–P1 (scikit-fem 12 for the bases; the assembly is a vectorised einsum, checked against scikit-fem forms to 1e-15).
  Axisymmetric weak form with the weight r, the hoop term 2η u_r v_r / r², u_r = 0 on the axis.
- Backward Euler. Viscosity from f of the last step. Convection linearised (Oseen, advecting velocity u^n), with SUPG
  (residual without the viscous term, τ = [(2|u|/h)² + 9(4ν/h²)²]^−1/2, h = half the element size). Backflow stabilisation at the outflow.
- One sparse LU (SuperLU, COLAMD) per step. The system is linear in the new ball speed U (U enters the Dirichlet values on the
  inflow and the wall, and the body force ρ(U − U^n)/dt), so two solves with one factorisation give y = y0 + U y1; the force is
  F = F0 + U F1, and the ball equation gives U. Implicit coupling, as in the FV code.
- Force on the ball: the consistent reaction force (the residual of the discrete momentum equation on the w-unknowns of the ball surface, times 2π).
- f on the P2 nodes: semi-Lagrangian advection (f^n interpolated at the departure point x − u^{n+1} dt, f = 0 below the inflow),
  then the exact exponential relaxation towards f̂(η(f) γ̇) at the new strain rate, γ̇ averaged from the elements to the nodes.
  No numerical diffusion apart from the interpolation; f clipped to [0, 1].
- Optional nonlocal length ℓ (P2, fluid only, zero normal gradient on the ball and the walls). Default `ell_mode="stress"`, as in the FV code now:
  f̂(σ_s) with (1 − ℓ²∇²) σ_s = σ. The old variant `"fhat"` smooths f̂ itself; the ℓ = 5 mm run used it.
- Time step min(0.5 ms, CFL 0.4 on the element size); in all WC runs it stayed at 0.5 ms.

### The ball equation (a correction to the brief)

With a body-fitted ball (a hole in the mesh) the correct equation is (μ + ρV) dU/dt = μg − F, not μ dU/dt = μg − F.
In the ball frame u' = u_lab + U e_z, so Du'/Dt = Du_lab/Dt + U̇ e_z: the fictitious force ρU̇ e_z cancels this term,
the ball-frame pressure equals the lab pressure, and F (ball frame) equals the lab force. The lab equation is m U̇ = μg − F with
the full mass m = μ + ρV. The FV code is right as it is: its penalisation force also holds the fluid inside the ball against the
fictitious force, F_pen = F + ρV U̇, so μU̇ = μg − F_pen is the same equation. With μ dU/dt = μg − F the FEM ball accelerated
about 1.7 times as fast at first (U(0.03 s) = 0.091 m/s, vs 0.052 m/s with the correct equation); with (μ + ρV) the two agree there to 1 % (U(0.1 s) = 0.1465 vs 0.1473 m/s at φ = 0.46).
ρV = 0.054 kg is larger than μ = 0.02 kg, so this matters for any oscillation frequency.
