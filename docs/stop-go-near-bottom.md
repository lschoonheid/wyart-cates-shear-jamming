# Stop-go cycles near the container bottom

Von Kann et al. (PRE 2013, Sec. III A/E, Sec. V): close to the bottom the object stops abruptly, 1 cm (4 cm ball) to
several cm (flat-bottomed 1.5 cm cylinder) above it, re-accelerates, and stops again: 2–3 cycles for the ball, up to 7 for
the cylinder, at all masses (also mu = 10 g, where there are no bulk oscillations). Their interpretation: the layer
between object and bottom is compressed (phi rises) until a jammed network bridges object and bottom. Stress in the
network drives Darcy flow of the interstitial fluid, the network relaxes, and the object moves again (0D model: relaxation
rate kappa ≈ 40 s⁻¹).

Two tests separate the mechanisms:
1. Continuum Wyart–Cates (finite volume) with a container bottom. phi is fixed and uniform, so there is no compaction and no
   Darcy flow; only the squeezed gap (shear rate ~ U R / gap) can jam the layer.
2. The LBM–DEM particle simulation with walls, where compaction and seepage emerge (section 2, in progress).

## 1. Continuum (finite volume) with a bottom

**Model change** (`experiments/wyart-cates/2d-fv/ballsolver.py`, `Params.bottom`): a solid floor at z_b(t), initially
`bottom` below the ball centre, moving up with U in the ball frame (dz_b/dt = U), so the ball approaches it. The floor is
penalised towards the floor velocity with a sub-cell volume fraction, so it moves smoothly through the grid; the nonlocal
smoothing has zero flux at the floor. The run stops when the gap is below 2 h (the resolution limit).
Run: `uv run simulate_settling.py --bottom 0.10 ...`. Runs `bot2_*` in `2d-fv/runs/`.

**Runs** (axisymmetric, eta_s = 6 mPa s, 6 cm container, h = 1.25 mm, ball starts at rest 8 cm above the bottom):

| run | bulk before the bottom | brake (abrupt drop of U) at gap | after the brake |
|---|---|---|---|
| Newtonian, eta = 0.242 Pa s | accelerates to 0.49 m/s | none: hits the bottom at ~0.47 m/s | — |
| phi = 0.455, mu = 50 g | steady ~0.14 m/s | ~1.4 cm (U 0.13 → 0.04 m/s) | creep 0.04 → 0.01 m/s to the bottom |
| phi = 0.46, mu = 10 g | nearly steady ~0.10 m/s | ~1.3 cm (→ 0.005 m/s) | creep ~0.007 m/s |
| phi = 0.46, mu = 50 g | stop-go oscillation 3.8 Hz | ~1.4 cm (→ 0.01 m/s) | creep ~0.011 m/s |
| phi = 0.46, mu = 132 g | stop-go oscillation | ~1.2 cm (→ 0.02 m/s) | creep ~0.012 m/s |

Figure: `experiments/wyart-cates/2d-fv/pinned/bottom_approach.png` (speed vs time and vs gap; run JSONs `bot*_*.json` next to it).
Animations: `docs/animations/fv_bot2_es6_phi0.460_mu0.05.mp4`, `fv_bot2_es6_phi0.455_mu0.05.mp4`.

**What is robust**
- A single abrupt brake at a gap of 1.2–1.4 cm (≈ 0.6–0.7 R) in every WC run, independent of mass (10–132 g) and of
  whether the bulk oscillates. The Newtonian control does not brake.
- Grid check (h = 1.25 → 0.625 mm; the last time U exceeds 0.06 m/s): phi = 0.455: 15.0 → 12.4 mm; phi = 0.46, 50 g:
  14.6 → 11.6 mm. The brake height drops ~20 % per halving, so it is not fully converged, but it stays at ~1.2 cm
  (≈ 0.3 D), and the creep after the brake persists (mean 0.009–0.016 m/s at h = 0.625 mm).
- This matches the height of von Kann's first stop for the ball (~1 cm) and their observation that the stop occurs at
  all masses, also where there are no bulk oscillations.
- The animation shows the cause: a jammed (cap-viscosity) layer forms in the squeezed gap and bridges ball and floor.

**What is not reproduced: the "go"**
After the brake the ball creeps to the bottom at ~0.01 m/s. It never re-accelerates towards its bulk speed, unlike the
experiment.
- Small spikes during the creep are numerical: they repeat exactly every grid cell of gap (1.25 mm), because the
  floor moves through the fixed staircase grid. Resetting f inside the floor made them much worse (first runs, `bot_*`);
  removing the reset reduced them. They are not physical "go" phases.
- Why WC cannot release: the jammed bridge carries the ball's weight, so the stress in it stays far above sigma*, and
  f̂(sigma) ≈ 1 keeps the layer frictional. Relaxation (strain gamma0 or time t_r) only acts when the stress drops, which
  does not happen while the ball rests on the bridge. In von Kann's picture the release comes from the layer's
  *packing* relaxing under load, through Darcy flow of fluid through the compacted grains. That needs phi to change,
  which this model does not allow.

**Conclusion (continuum)**
Shear jamming of the squeezed gap alone explains the first stop and its height, without compaction. It does not explain
the repeated stop-go: that needs a release mechanism under load, such as the compaction/Darcy relaxation of von Kann
(or dilatancy and pore pressure in a two-phase model).

## 2. LBM–DEM particle simulation with walls

Full write-up: `docs/lbm-dem-stopgo.md`. Code: `experiments/wyart-cates/2d-lbm-dem/` (`--walls` mode).

**Model change:** no-slip walls at the bottom and top (fluid and DEM; the wall is a flat body with the same contact law),
x periodic, no body-force or frame correction. The disks are density-matched (as von Kann's CsCl suspension); only the
intruder has weight, and the bottom carries it. Box 80a x 160a, 2168 disks; the intruder (diameter D = 16a) falls 104a.

**Validation:** Poiseuille flow between the walls within 0.65 % (GPU); closed-box hydrostatics within 0.4 %; a single disk
approaching the wall follows the expected drag within 3–10 % down to a gap of 0.06a and comes to rest without instability.

**Result: stop-go with friction, none without** (`fig_stopgo_compare.png`):
- mu = 0 (3 runs, same load and same speed): the intruder keeps 0.8–1.0 of its approach speed down to a few a, pushes
  the disks aside and hits the wall.
- mu = 1 (11 runs, phi = 0.78–0.80):
  - full stop well above the bottom: first stop at 0.1–1.9 D (median ~1.2 D);
  - then 1–7 restarts (median 3), with stops at gaps of about 30 → 20 → 6 → 2.5a;
  - between stops it re-accelerates to 0.3–1.9 of its approach speed; stops last 16–350 t0;
  - during a stop a frictional contact network fans out from the intruder to the wall, and the wall under it carries
    1–6 times the intruder's weight.
- Caused by the wall: in periodic bulk runs with the same parameters the speed never drops below 0.18 of its mean.
- Not an inertial bounce: the number of restarts does not follow the intruder mass, and 4x stiffer contacts do not
  shorten the cycle.
- Permeability (set by the hydrodynamic "shrink" of the disks): a less permeable packing gives more and earlier stops
  (shrink 0.1a: 4 restarts; default 0.2a: 1; 0.3a: 1, first stop only 1.8a above the wall). The stop durations show no
  clean trend, so seepage setting the relaxation time is not demonstrated.

Animations: `docs/animations/dem_stopgo_W_p80_mu1_S10.mp4`, `dem_stopgo_W_p80_mu1_S10_vs_W_p80_mu0_S10.mp4`,
`dem_stopgo_W_p80_mu1_S10_rho10.mp4`, `dem_stopgo_rho1000_vs_rho10.mp4`.

**Caveats:**
- 2D; the permeability comes from the artificial hydrodynamic shrink, and disks form layers at a flat wall.
- phi under the intruder does not rise measurably before a stop, so von Kann's compaction signal is not seen directly.
- Small box (5 D wide, 6.5 D of fall); one run per condition (two packings for the main case); large scatter.
- The lightest intruder (rho = 10) already fluctuates strongly far from the wall, so its stops are less clear-cut.
- The model's lubrication prefactor is 1/4 of the 2D squeeze-flow value (left unchanged for comparability with the
  bulk runs; one run with the theory value gave 4 restarts and long stops).

## 3. Combined conclusion

| | first stop above the bottom | repeated stop-go | needs friction |
|---|---|---|---|
| experiment (von Kann) | ball ~1 cm (≈ 0.25 D), cylinder several cm | 2–3 (ball), up to 7 (cylinder) | (only cornstarch shows it) |
| WC continuum (fixed phi) | yes, ~1.2–1.5 cm (≈ 0.3 D; −20 % per grid halving) | no: creeps after one brake | yes (Newtonian: no stop) |
| LBM–DEM (2D particles) | yes, median ~1.2 D | yes, 1–7 restarts | yes (mu = 0: no stop) |

- The first stop needs only shear jamming of the squeezed gap: the continuum model gets it, at the right height.
- The repeated "go" needs a jammed bridge that can give way while it is still loaded. The particle model has that (the
  contact network rearranges and the packing can move); the WC continuum cannot, because its stress-controlled f stays
  ≈ 1 under the ball's weight.
- Whether the release is set by fluid seepage (von Kann's Darcy picture) is not proven: permeability changes the number
  of stops but not cleanly their duration.
