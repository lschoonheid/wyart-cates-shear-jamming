# LBM–DEM proof of concept: does a settling intruder oscillate in a dense 2D frictional suspension?

Written 2026-12-14 (overnight, autonomous run). Code: `experiments/wyart-cates/2d-lbm-dem/`
(README there lists the files and how to run them). All numbers below come from the JSON files in that folder
(`analysis.json`, `runs/*.json`); all figures `fig_*.png` named below are in that folder too.

## Summary

- **Built:** a 2D LBM (D2Q9, partially saturated method) + DEM code with the critical-load contact model
  (repulsion, regularised lubrication, Coulomb friction μ = 1), fluid on the GPU (Taichi/Vulkan), DEM on the
  CPU (numba): ~500–700 LBM steps/s for 1.5·10⁵ nodes and ~1600 disks (6000 t0 in ~20–25 min).
- **Validated:** single-disk drag within 5–7 % of Hasimoto's periodic-array result; jamming fractions
  0.817 (μ = 0) and 0.736 (μ = 1) under isotropic compression; contacts (h < 0) appear when the load exceeds
  the repulsion scale; a 5× change of the time scale (fluid/particle inertia, Mach) changes U by ≤ 7 %.
- **Flow curve of the intruder:** friction turns a nearly linear U(S) (μ = 0) into continuous thickening
  (φ = 0.78), a nearly flat curve (φ = 0.80) and shear jamming with U decreasing with S (φ = 0.82).
  So the frictional shear-jamming fraction of this setup is φ_m ≈ 0.81.
- **Oscillations: yes, with friction, near φ_m, for a heavy intruder.** At φ = 0.80, S = 10, ρ = 1000 the
  speed oscillates for the whole run (≈ 15 cycles in 6000 t0), peak-to-trough ≈ 65–75 % of the mean, period
  340–470 t0 (two packings, and with 4× stiffer contacts); the contact fraction near the intruder lags the
  speed by 70–90 t0. At φ = 0.81–0.82 the oscillation becomes stop–go (speed down to ≈ 0, period 270–350 t0,
  peak-to-trough 1.5× the mean). **With μ = 0 the same runs settle steadily** (std/U = 1–4 %, both at the
  same load and at the same speed); at φ = 0.78 (continuous thickening) there are no oscillations either.
  The period does not change when the contact stiffness is ×4, and it scales roughly as √(intruder mass)
  (ρ = 100: 120 t0; 300: 264 t0; 1000: 430–470 t0).
- **Caveats:** 2D, small periodic box (intruder radius 8 a, box 80 a × 120 a = 5 × 7.5 intruder diameters),
  hydrodynamic radius shrunk by 0.2 a to let the fluid through (little pore-pressure feedback), the scale
  separation (ε ~ 10⁻⁵) reached only through an unphysically dense intruder (ρ = 1000 ρ_f; the real ball
  gets it from R/a ~ 10³), one or two runs per condition, light-intruder speeds scatter by a factor 2 between
  packings. Not tested: box size, resolution for the heavy runs, tangential lubrication. A qualitative proof
  of concept, not a quantitative model of von Kann et al. (their ~40 Hz cannot be mapped onto our t0
  without a calibrated σ* and grain size).

## What was built

A 2D lattice Boltzmann fluid coupled to discrete element disks, with the critical-load (CLM) contact model
that gives shear thickening in particle simulations (Seto et al. 2013; Mari et al. 2014). Parameters follow
the 3D LBM–DEM impact simulations of Pradipto & Hayakawa (2020, 2021) where possible.

| Part | Choice | Where |
|---|---|---|
| Fluid | D2Q9 BGK, tau = 1 (nu = 1/6), periodic box 320 × 480 nodes (80 a × 120 a) | `lbmdem.py`, `lbm_gpu.py` |
| Coupling | Partially saturated method (Noble & Torczynski 1998), solid fraction from the signed distance, ≤ 2 disks per node | same |
| Resolution | small radius a = 4 nodes (Δx = 0.25 a; Pradipto: 0.2 a), large radius 1.4 a, intruder R = 8 a | `simulate_intruder.py` |
| Hydrodynamic radius | r − 0.2 a (2D trick: touching disks would otherwise close the pores, the fluid could not pass) | `lbmdem.py` |
| Lubrication | normal squeeze force between two cylinders, F = (3π / 2√2) η (R*/h)^{3/2} v_n minus its value at h_c = 0.5 a, regularised at h_min = 0.01 a; implicit in the velocity update. No tangential lubrication. | `dem_substeps` |
| Repulsion | F_R (2R*/a) exp(−h/λ), λ = 0.02 a; constant F_R in contact | same |
| Contact | h < 0: linear spring k_n = 2000 F_R / a (overlap ≈ 0.03 a at 60 F_R), dashpot (0.2 of critical), tangential spring k_t = k_n/2 with Coulomb limit μ k_n (−h), μ = 1 or 0 | same |
| Gravity | weight W on the intruder only (suspension disks neutrally buoyant). Periodic box: a uniform body force balances W | `Sim._body_force_density` |
| Integration | 1 LBM step, then 3 DEM sub-steps; hydrodynamic force held over the sub-steps | `Sim.step` |
| Hardware | fluid on the GPU (Taichi/Vulkan, f32, stored as f − w_i), DEM on the CPU (numba, f64) | |

Two frames for the body force. `zero_momentum`: the total upward force equals W (periodic sedimentation;
the suspension moves up as the intruder moves down). `suspension`: the upward force on fluid + disks equals
the force of the intruder on them, plus a slow feedback, so the suspension stays at rest on average (like a
container held by its walls). The heavy intruder needs the second: with zero total momentum, a heavy intruder
would push the whole suspension upward at ~0.04 lattice units (Mach ~0.07).

Units: stress σ* = F_R / a (onset stress scale), time t0 = η a / F_R (inverse onset rate), speed a / t0.
Load S = (W / 2R) / σ*. Production runs: F_R = 5e-3 (t0 = 133 LBM steps, a/t0 = 0.03 lattice units).
Intruder mass is a separate knob: ρ = intruder/fluid density (only the mass; the weight is set by S).

## Validation

**Single disk in pure fluid** (`validate_single_disk.py`, `validate_single_disk.json`, left of `fig_validation.png`).
One disk settles in a periodic square box at area fraction c = 0.056; compared with the Stokes drag of a
square array of cylinders, F = 4πηU / (−½ ln c − 0.738 + c − 0.887c² + 2.039c³) (Hasimoto 1959).

| Hydrodynamic radius (nodes) | Box | F / F_Hasimoto | R_eff / R_h | Re |
|---|---|---|---|---|
| 8 | 60² | 0.934 | 0.943 | 0.21 |
| 16 | 120² | 0.943 | 0.951 | 0.41 |
| 32 | 240² | 0.949 | 0.955 | 0.81 |

The drag is 5–7 % low, i.e. the PSM disk is hydrodynamically ~5 % smaller than its nominal radius,
and converges slowly with resolution. Good enough for a qualitative study. (The suspension disks have
r_h = 3.2 and 4.8 nodes, so their own drag is less accurate than this test; the near field is replaced
by the analytic lubrication anyway.)

**Jamming fractions** (`estimate_jamming.py`, `estimate_jamming.json`, right of `fig_validation.png`).
DEM-only isotropic compression, step-and-relax, 3 seeds: φ_J = 0.817 ± 0.002 (μ = 0) and
0.736 ± 0.006 (μ = 1). Literature values for this 50:50, 1:1.4 bidisperse mixture are ≈ 0.84 (frictionless)
and ≈ 0.76–0.78 (μ = 1, depends on protocol); our relaxation is capped at 6000 steps per increment, which
biases both values low by ~0.02. So the DST-like window φ_m < φ < φ_0 is roughly 0.74–0.84, and
**φ = 0.78 is just above the frictional jamming fraction**, as the lead's continuum result suggests.

**Contacts appear above the repulsion scale** (calibration runs, right of `fig_flow_curve.png`): the fraction
of near pairs (gap < 0.1 a) that are in contact (h < 0, where friction acts) near the intruder rises
from 0.10–0.11 at S = 1 to 0.25 at S = 3, 0.34–0.42 at S = 10 and 0.43–0.53 at S = 30, for both μ.
The repulsion is overcome when the local stress exceeds ~σ* — as in the critical-load model.

**Scaling check** (F_R = 1e-3 against 5e-3, i.e. t0 = 667 against 133 LBM steps; same dimensionless run):
the intruder speed U(t)/(a/t0) agrees within ~10 % over the 150 t0 of the slower runs
(`fr1e-3_*` against `cal_p78_mu1_S1/S3`). Fluid inertia and disk inertia (both change by 5x) thus do
not matter much at S ≤ 3.

## Performance

System: 320 × 480 = 153 600 nodes, 1577 disks + intruder, 3 DEM sub-steps per LBM step. AMD RX 7900 XTX
(Taichi 1.7.4, Vulkan) for the fluid, 8 CPU threads (numba) for the DEM; the machine was shared with other jobs.

| Variant | LBM steps/s | effective MLUPS | wall time per t0 (133 steps) |
|---|---|---|---|
| all on CPU (numba, 8 threads) | 53–76 | 8–12 | ~2 s |
| fluid on GPU, DEM on CPU (production) | 260–710 (load-dependent) | 40–110 | 0.2–0.5 s |
| GPU collide+stream kernel alone | 13 000 | 1 900 | — |

Per step (GPU variant): host↔device transfer and synchronisation ≈ 1 ms, DEM (pair list + 3 sub-steps,
serial numba) ≈ 1.2 ms, GPU kernels ≈ 0.15 ms. The fluid is thus almost free; the serial DEM and the
per-step synchronisation set the speed. A 800 000-step heavy-intruder run (6000 t0) took 19–25 min.
Next speed-ups (not done): DEM on the GPU too (removes the sync; then ~5–10x), or several fluid steps per
DEM step. Memory: < 100 MB GPU, < 1 GB RAM.



## Results

All runs: periodic box 80 a × 120 a, R = 8 a, a = 4 nodes, F_R = 5e-3, 100 000 steps (750 t0) for the light
intruder (ρ = 4) and 800 000 steps (6000 t0) for the heavy one (ρ = 1000; ρ = 100 and 300: 3000 and 3750 t0).
Statistics over the last half of
each run (`analysis.json`). U is the intruder speed relative to the mean fluid velocity, in a/t0.

### 1. The intruder "flow curve": friction turns continuous thickening into shear jamming (`fig_flow_curve.png`)

Mean speed U of a light intruder (ρ = 4) against the load S:

| φ | μ | S = 1 | S = 3 | S = 10 | S = 30 |
|---|---|---|---|---|---|
| 0.78 | 0 | 0.050 | 0.163 | 0.689 | 1.89 |
| 0.78 | 1 | 0.046 | 0.083 | 0.308 | 0.688 |
| 0.80 | 0 | — | 0.083 | 0.442 | — |
| 0.80 | 1 | 0.030 | 0.043 | 0.067 | — |
| 0.82 | 0 | — | 0.056 | 0.188 | — |
| 0.82 | 1 | 0.010 | 0.005 | 0.0005 | — |

- μ = 0: U grows about linearly with S (U ∝ S^1.0–1.1 at φ = 0.78): no thickening. (At S ≥ 10 the intruder
  Reynolds number is 5–22 with the solvent viscosity, so those points are partly inertial.)
- μ = 1: the response thickens with φ. At φ = 0.78, U ∝ S^0.8 (continuous thickening); at φ = 0.80 the
  curve is almost flat (U rises only 2.2× while S rises 10×: near-DST); at φ = 0.82, U *decreases* with S
  and the intruder is arrested at S = 10 (shear jamming; the contact network spans the box, 62 % of all
  near pairs in contact). This is the backward-bending / shear-jamming flow curve that Richards et al.
  need for oscillations, and it is caused by friction: at the same φ and S the frictionless suspension flows
  (U = 0.19 at φ = 0.82, S = 10).
- So in this geometry the frictional (shear) jamming fraction is φ_m ≈ 0.81 ± 0.01, higher than the
  isotropic-compression estimate 0.74 (the intruder dilates its neighbourhood; the hydrodynamic radius
  shrink makes the suspension permeable, so there is little pore-pressure confinement).
- The contact fraction near the intruder rises with S for both μ (right panel); the difference is
  only what the contacts do (sliding resistance with μ = 1).
- The weight is carried almost entirely by contacts (repulsion + contact forces = 0.8–1.0 W in the frictional
  runs); lubrication carries 2–10 % and the resolved hydrodynamic force the rest.

### 2. φ = 0.78 (well below φ_m in this geometry): no oscillations (`fig_series_p78_heavy.png`)

Heavy intruder, S = 3: U = 0.166 (μ = 1) and 0.237 (μ = 0); relative standard deviation 5 % (μ = 1) and
1 % (μ = 0); no spectral peak (`fig_spectra_heavy.png`, featureless red spectrum; μ = 1 has ~10× more
power at f < 0.02/t0). The light intruder at the same φ fluctuates by 20–30 % but irregularly
(autocorrelation shows no second maximum). Both heavy runs speed up slowly over 6000 t0 (by ~2×
for μ = 1), probably because the intruder passes repeatedly through its own wake in the periodic box (it
travels 870–1320 a = 7–11 box heights): treat that drift as an artefact.

### 3. φ = 0.80, S = 10 (just below φ_m, on the flat part of the flow curve): sustained oscillations with friction

Light intruder (ρ = 4, `fig_series_p80_light.png`): with μ = 1 the speed is intermittent — a crawl at
U ≈ 0.03–0.05 interrupted by bursts to 0.1–0.2 (std/U = 0.59, 6 peaks in 375 t0, mean spacing 65 t0 with a
coefficient of variation (CV) of 0.36). With μ = 0 at the same load it moves 6.6× faster (U = 0.44) and
fluctuates by ±10 % without bursts.

Heavy intruder (ρ = 1000, `fig_series_p80_heavy.png`, `fig_cycle_heavy_p80_mu1_S10.png`):

- **μ = 1: sustained, quasi-periodic oscillations over the whole 6000 t0 run** (≈ 15 cycles). Mean speed
  U = 0.087 a/t0; the smoothed speed swings between 0.05–0.06 (troughs) and 0.11–0.12 (peaks), i.e.
  **peak-to-trough ≈ 65–80 % of the mean** (std/U = 0.25). Period between speed peaks 340–430 t0 (mean
  over the last half, depending on the peak threshold; CV 0.16–0.34); in LBM time 45 000–57 000 steps.
  The rise takes slightly longer than the fall (≈ 1.15×).
- The contact fraction near the intruder oscillates with the speed but **lags it**: the cross-correlation of
  speed and contact fraction peaks at +67 t0 (value 0.43) and is most negative at −70 t0 (−0.56): the
  intruder speeds up → frictional contacts build up in front of it over ~70 t0 (≈ 6 a of travel) → the
  drag rises and the intruder slows → contacts relax → it speeds up again. This is the delayed feedback of
  the Richards et al. picture (inertia + finite contact-formation strain).
- The final snapshot (`fig_snapshot_heavy_p80_mu1_S10.png`, taken near a speed minimum) shows a frictional
  force network fanning out below the intruder through the whole lower half of the box: a transient jammed
  front, as in the continuum model of the lead.
- **μ = 0, same load (S = 10): no oscillation.** U = 0.46, std/U = 0.01, no peaks; speed–contact
  correlation 0.13.
- **μ = 0 at about the same speed (S = 3, `heavy_p80_mu0_S3`): no oscillation either.** U = 0.14 (vs 0.087
  for μ = 1 at S = 10), std/U = 0.03, no peaks above the threshold; only a slow drift. So the oscillation is
  not a matter of the speed or Reynolds number (Re = 1.6 here vs 1.0 for the oscillating run): it needs friction.
- **Mass dependence** (`fig_period_mass.png`): ρ = 100 gives the same kind of oscillation (U = 0.092,
  std/U = 0.38, 13 peaks, period 119 t0, CV 0.35); ρ = 4 gives bursts spaced 65 t0. ρ = 300 (3750 t0):
  U = 0.084, std/U = 0.37, period 264 t0 (CV 0.24), peak-to-trough 98 % of the mean.
  From ρ = 100 via 300 to 1000 the period goes 119 → 264 → 430–470 t0, i.e. ∝ ρ^0.55–0.6 ≈ √(mass), as for a mass on a
  spring, not like the inertial time t_i = mU/W ∝ mass (t_i = 76 t0 for ρ = 1000, so period ≈ 5 t_i).
  **The spring is not the contact stiffness:** with k_n × 4 and h_min / 4 (`heavy_p80_mu1_S10_stiff`;
  max overlap 0.037 a instead of 0.087 a) the oscillation is unchanged: period 440 t0 (CV 0.13),
  peak-to-trough 73 % of the mean, U = 0.10, speed→contact lag 76 t0 (0.50). A contact-elastic oscillation
  would have halved its period. The effective spring constant, k = m(2π/T)² ≈ 0.045 lattice units, means
  the resisting force rises by W over ≈ 4.5 a ≈ 0.56 R of intruder travel: a *strain*-controlled build-up of
  the frictional network in front of the intruder (contacts form over a strain of order 0.5), which is the
  "contacts form over a strain γ0" ingredient of the Wyart–Cates/Richards dynamics. With such a
  displacement-controlled force and a heavy intruder, a period ∝ √m is what one expects.
- **Another packing** (`heavy_p80_mu1_S10_seed2`, `fig_series_p80_robust.png`): same behaviour. U = 0.091,
  std/U = 0.25, period 471 t0 (CV 0.29), peak-to-trough 65 % of the mean, speed→contact lag 88 t0 (0.47).
  Unlike the light-intruder runs (factor-2 scatter in U between packings), the heavy runs agree within 5 %
  in U and ~10 % in the period.


### 4. At and just above φ_m: φ = 0.81 and 0.82 (stop–go)

Heavy intruder at φ = 0.82, S = 3, μ = 1 (`fig_series_p81_p82_heavy.png`): **stop–go oscillations.** The
light intruder at these conditions crawls at U = 0.005; the heavy one keeps moving at U = 0.015 on average
but in cycles in which the speed drops to zero (and briefly reverses, down to −0.008: the intruder bounces
back on the jammed layer) and recovers to 0.02–0.044. Last half: std/U = 0.65, 9 peaks, period 348 t0
(CV 0.23), peak-to-trough 1.5× the mean. Speed–contact-fraction cross-correlation peaks at +89 t0 (0.44),
as at φ = 0.80.**The frictionless control (`heavy_p82_mu0_S3`, 4500 t0) settles steadily**:
U = 0.050, std/U = 0.04, no peaks.

Heavy intruder at φ = 0.81, S = 10, μ = 1 (same figure): also stop–go, less regular. U = 0.025,
std/U = 0.77, 11 peaks in the last half, period 268 t0 (CV 0.45), peak-to-trough 1.5× the mean; the speed
drops to ≈ 0 (briefly −0.01) in most cycles and the global contact fraction is 0.52 (a nearly box-spanning
frictional network that forms and fails).


### 5. Physical-correctness checks

**Resolution and contact/lubrication parameters** (light intruder, φ = 0.78, S = 3, μ = 1, 750 t0;
`sens_*` against `cal_p78_mu1_S3`):

| Run | change | U | std/U | contact fraction near intruder |
|---|---|---|---|---|
| `cal_p78_mu1_S3` | reference (seed 1) | 0.083 | 0.22 | 0.27 |
| `sens_seed2` | other random packing | 0.154 | 0.15 | 0.20 |
| `sens_hmin0.0025` | lubrication cutoff h_min / 4 | 0.101 | 0.11 | 0.20 |
| `sens_kn4` | contact stiffness × 4 (4 sub-steps) | 0.088 | 0.28 | 0.24 |
| `sens_a6` | a = 6 nodes (box, R, F_R a kept) | 0.054 | 0.24 | 0.24 |

The packing alone changes U by a factor 1.9. All parameter changes fall inside that range, so with single
750-t0 runs we cannot resolve their effect on U; the contact fraction (0.20–0.27) and the irregular,
non-periodic character of the fluctuations are the same in all of them. The resolution change gives the
lowest U (−35 %); a real convergence test needs ensembles. For the oscillating heavy runs the picture is much tighter: two packings and the stiff-contact variant
give U = 0.087–0.10, std/U = 0.25–0.26 and periods 430–470 t0 (section 3).

**Fluid and particle inertia, Mach number.** The scaling check (F_R = 1e-3 vs 5e-3, 5× slower dynamics in
lattice units, so 5× smaller Mach, Reynolds and disk Stokes numbers) changed U by 1.5 % (S = 1) and 7 %
(S = 3). Regime numbers per run are in `analysis.json`:

| Run | intruder Ma (max) | fluid Ma (max) | max abs(ρ − 1) | intruder Re = U 2R/ν | disk St = aU/ν |
|---|---|---|---|---|---|
| φ = 0.80, μ = 1, S = 10, heavy (oscillating) | 0.008 | 0.018 | 0.027 | 1.0 | 0.06 |
| φ = 0.80, μ = 0, S = 10, heavy | 0.024 | 0.035 | 0.040 | 5.2 | 0.33 |
| φ = 0.78, μ = 1, S = 3, light | 0.010 | 0.012 | 0.010 | 1.0 | 0.06 |
| φ = 0.78, μ = 0, S = 30, light | 0.105 | — | — | 22 | 1.4 |

Re is computed with the solvent viscosity; with the suspension's effective viscosity (10–100× larger) the
flow around the intruder is viscous. The disk Stokes number aU/ν (an upper bound, γ̇ ≈ U/a) is ≤ 0.1 in the
runs that matter, i.e. the suspension disks are nearly overdamped, as in the Seto/Mari simulations.
Density deviations of 1–4 % occur at a few nodes (probably in the thin gaps and inside the PSM disks);
the frictionless S ≥ 10 runs are the least reliable (Ma up to 0.1 at S = 30).

**Overlaps.** Max overlap 0.01–0.04 a in most runs, but up to 0.09 a in the oscillating heavy run (the heavy
intruder hits the jammed layer) and 0.11 a at S = 30. With k_n × 4 and h_min / 4 the oscillating heavy run keeps its period and amplitude (section 3), with max overlap 0.037 a: the overlaps do not drive the result.

**Other possible artefacts.** (i) Periodic box: the intruder meets its own wake every 120 a (see the slow
drift at φ = 0.78). The oscillation period at φ = 0.80 (~350–400 t0, i.e. 30–35 a of travel) is not the
wake-return time (≈ 1400 t0) and not a box acoustic or viscous time (sound crossing ≈ 6 t0; L²/ν ≈ 4600 t0).
(ii) The `suspension` frame feedback (relaxation 2000 steps = 15 t0) is much faster than the oscillation and
keeps the mean suspension velocity below 1 % of U. (iii) The PSM coupling of the intruder is explicit; the
heavy intruder (ρ = 1000) is far from the light-particle instability of explicit coupling.


## Interpretation

- **Where:** the oscillations appear only with friction and only near the frictional shear-jamming fraction
  of this setup (φ = 0.80–0.82, with φ_m ≈ 0.81), where the intruder flow curve is flat or bends backwards.
  Below (φ = 0.78, continuous thickening) the heavy intruder settles steadily. This matches the lead's
  continuum result (oscillations only just above φ_m) and the condition of Richards et al. (a backward-
  bending or shear-jamming flow curve).
- **How:** the frictional contact fraction in front of the intruder follows the speed with a delay of
  70–90 t0 (≈ 6–8 a of travel), and the resisting force builds up over ≈ 0.5 R of travel. The intruder
  overshoots into a frictional (transiently jammed) layer, is braked, the layer fails/relaxes, and it
  accelerates again; at φ ≥ 0.81 this becomes stop–go with brief rebounds. This is the inertia +
  contact-formation competition of Richards et al., in a spatially extended form (a jammed front, as in
  the continuum model).
- **Scale separation:** with Richards' definition ε = t_c / t_i, t_c = γ0 η/σ* = γ0 t0 and
  t_i = m / (K η) (K ≈ 9.5, the solvent drag coefficient of the intruder in this box), we get
  ε ≈ 0.7–3·10⁻⁵ for ρ = 1000, 2–11·10⁻⁵ for ρ = 300, 0.7–3·10⁻⁴ for ρ = 100 and 2–8·10⁻³ for ρ = 4
  (for γ0 = 0.1–0.5).
  Regular oscillations at ρ = 1000 (ε near the ε_c^max ≈ 2·10⁻⁵ of Richards et al.), less regular ones at
  ρ = 100, only noisy bursts at ρ = 4: qualitatively the trend the theory predicts. (ε_c depends on the flow
  curve, so this is not a quantitative test.)
- **Period:** ∝ √m between ρ = 100 and 1000 (not ∝ t_i): with a displacement-controlled build-up of the
  friction network, the intruder behaves like a mass on a soft, dissipative, history-dependent spring. The
  spring is not the contact stiffness (k_n × 4 leaves the period unchanged).
- **What might be numerical:** (i) the periodic box — the intruder re-enters its own wake every ~1400 t0
  (φ = 0.80) and the box is only 5 intruder diameters wide, so the size of the jammed front is limited by the
  box; the period might depend on box size (not tested); (ii) the 2D hydrodynamic-radius shrink, which makes
  the suspension permeable and removes most pore-pressure (dilatancy) feedback — the opposite of the
  von Kann stop–go mechanism near the bottom, so our oscillations are a friction/inertia effect, not a
  pore-pressure one; (iii) the unphysical intruder density (ρ = 1000) used to reach small ε;
  (iv) single long runs per condition (2 packings for the main case).

## Verdict on feasibility

A 2D LBM–DEM model with critical-load friction **does produce sustained, friction-dependent velocity
oscillations of a heavy settling intruder** near frictional shear jamming, in a few hours of compute on one
consumer GPU + 8 CPU threads. As a qualitative proof of concept: yes. As a quantitative model of
von Kann et al.: no — that needs 3D (or quasi-2D with 3D hydrodynamics), a real container with a bottom,
R/a ≥ 20–30 (instead of an unphysically dense intruder), ensembles, a calibrated flow curve, and the DEM on
the GPU for the ~10–100× more particles and time steps (see next section).

## What would be needed to make this quantitative

- **Scale separation.** The oscillation criterion of Richards et al. is ε = t_c / t_i < ε_c, with ε_c^max ≈ 2e-5
  for the cornstarch Wyart–Cates flow curve. For an intruder ε ∝ (ρ_f/ρ_i) (a/R)² (in 2D): the real ball has
  R/a ~ 10³, we have R/a = 8. The intruder density ρ_i = 1000 ρ_f is a stand-in for the missing (R/a)², but
  it also makes the intruder respond only on t_i ~ 10²–10³ t0, so runs of 10⁴ t0 (10⁶ steps) are the minimum.
  A real test needs R/a ≥ 20–30 and N ~ 10⁵ disks (or 3D, N ~ 10⁶).
- **The flow curve first.** Map φ_DST, φ_m and the steady flow curve of this exact model in simple shear
  (Lees–Edwards boundaries), so that the intruder runs can be placed in the S-shaped region on purpose. Here
  the window was found by trial (φ = 0.78–0.82).
- **Geometry.** Walls/bottom instead of a periodic box (the intruder meets its own wake every 120 a; the
  slow speed-up in the heavy runs is probably that); a box much wider than the intruder (here 80 a = 5 D).
- **3D or quasi-2D hydrodynamics.** 2D disks close the pores when they touch; we shrank the hydrodynamic radius
  by 0.2 a to let fluid pass. That changes the permeability and the dilatancy coupling (pore pressure), which
  is central in the von Kann stop–go picture.
- **Lubrication.** Only the normal squeeze term is added; tangential and rotational lubrication are missing
  (they are weak, ~ln or (R/h)^{1/2} in 2D, but they set the frictionless viscosity near jamming).
- **Resolution and statistics.** a = 4 nodes is coarse (PSM drag ~5 % low; a = 6 changed U by −35 %, within
  the factor-2 packing-to-packing scatter of the light runs). Ensembles of 5–10 packings per point and longer runs are needed.
- **Speed.** Move the DEM to the GPU too (the per-step host–device sync and the serial DEM now limit the speed
  to ~500 steps/s; the fluid alone runs at ~1.9 GLUPS).

## Sources

- von Kann, Snoeijer, van der Meer, *Velocity oscillations and stop-go cycles: the trajectory of an object
  settling in a cornstarch suspension*, PRE 87, 042301 (2013). https://doi.org/10.1103/PhysRevE.87.042301 (copy in `context/`)
- Richards, Royer, Liebchen, Guy, Poon, *Competing timescales lead to oscillations in shear-thickening
  suspensions*, PRL 123, 038004 (2019). https://doi.org/10.1103/PhysRevLett.123.038004 (copy in `context/`)
- Wyart & Cates, *Discontinuous shear thickening without inertia in dense non-Brownian suspensions*,
  PRL 112, 098302 (2014). https://doi.org/10.1103/PhysRevLett.112.098302 (copy in `context/`)
- Seto, Mari, Morris, Denn, *Discontinuous shear thickening of frictional hard-sphere suspensions*,
  PRL 111, 218301 (2013). https://arxiv.org/abs/1306.5985
- Mari, Seto, Morris, Denn, *Shear thickening, frictionless and frictional rheologies in non-Brownian
  suspensions*, J. Rheol. 58, 1693 (2014). https://arxiv.org/abs/1403.6793
- Pradipto & Hayakawa, 3D LBM–DEM of an impactor in a dense frictional suspension: Phys. Rev. Fluids 6,
  033301 (2021), https://arxiv.org/abs/2005.02719 ; Soft Matter 16, 945 (2020), https://arxiv.org/abs/1904.02929
- Noble & Torczynski, *A lattice-Boltzmann method for partially saturated computational cells*,
  Int. J. Mod. Phys. C 9, 1189 (1998). https://doi.org/10.1142/S0129183198001084
- Hasimoto, *On the periodic fundamental solutions of the Stokes equations and their application to viscous
  flow past a cubic array of spheres*, J. Fluid Mech. 5, 317 (1959) (includes the 2D square array of cylinders). https://doi.org/10.1017/S0022112059000222
- Taichi (GPU kernels): https://github.com/taichi-dev/taichi
