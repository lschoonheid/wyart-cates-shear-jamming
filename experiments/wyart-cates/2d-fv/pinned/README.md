# Pinned results (finite volume)

## v5: container bottom and body shapes (2026-12-14 afternoon)

- Container bottom (`--bottom 0.10`; runs `bot_newt0.242_mu0.05`, `bot2_es6_*`; figure `bottom_approach.png`): every WC run
  brakes once, abruptly, at a gap of ~1.2–1.5 cm (h = 1.25 mm; ~20 % lower at h = 0.625 mm), then creeps at ~0.01 m/s.
  The Newtonian control does not brake. No genuine re-acceleration (the small spikes repeat every grid cell: numerical).
  Write-up: `docs/stop-go-near-bottom.md`.
- Body shapes, R = 2 cm, mu = 50 g (`shp_R2_*`): sphere 3.8 Hz; flat cylinder (L = 4 cm) 3.8 Hz; long rod 2.9 Hz
  (flat tip) / 2.7 Hz (round tip). Write-up: `docs/shape-study.md`.

## v4: oscillation without wall contact (2026-12-14 ~06:55)

Does the oscillation need the jammed band to bridge to the container wall? No.
- Axisymmetric, eta_s = 6 mPa s, phi = 0.46, mu = 50 g, ell = 2 mm (stress smoothing), container radius 15 cm,
  long domain (z from -24 to +24 cm), h = 2.5 mm, 6 s (`es6_ell2_Rc0.15_long_T6_phi0.460_mu0.05`): nearly steady for
  ~2 s, then a slowly growing (Hopf-like) instability into a sustained oscillation, 1.7 Hz, U between ~0.115 and 0.21 m/s
  (mean 0.151, p2p 0.10 m/s). The jammed region (|r| < ~8 cm) never touches the wall at 15 cm.
- Planar, 25 cm half-channel, same settings (`planar_lbmcase_ell2_Rc0.25_phi0.458`): 4.15 Hz, mean 0.323, p2p 0.156 m/s.
- Planar, the lead's LBM comparison case with a 15 cm half-channel, ell = 2 mm, h = 2 mm (`planar_lbmcase_ell2_Rc0.15_phi0.458`):
  clean 4.2 Hz limit cycle, mean 0.295 m/s, p2p 0.14 m/s; the jammed cloud (|x| < ~7 cm) stays away from the wall.
Walls change frequency and amplitude (container radius 6 / 8 / 10 / 15 cm with ell = 2 mm: 4.1-4.4 / 2.0 / 1.8 / 1.7 Hz),
but they are not required -- AT ell = 2 mm. Grid check (`es6_ell2_Rc0.15_h1.25_T6_phi0.460_mu0.05`, h = 1.25 mm, 6 s):
onset at ~1.8 s, then 8 sustained cycles, 1.6 Hz, mean 0.135 m/s, p2p 0.089 m/s (h = 2.5 mm: 1.7 Hz, 0.151, 0.10).
ell = 1 mm, 6 cm container: 3.7 / 3.4 Hz, mean 0.031 / 0.026, p2p 0.022 / 0.016 m/s at h = 1.25 / 0.625 mm.
ell = 1 mm, 15 cm container, h = 1.25 mm, 4 s: no sustained cycle (slowly growing wobbles, p2p 0.031 m/s in the last second, mean 0.145 m/s).
Caveat (07:15): in the converged small-ell limit of the planar LBM (ell = 0.5 mm, R/dx = 80; `../../2d-lbm/pinned/README.md`)
the large stop-go cycle is anchored to the walls; in a 15 cm half-channel only weak irregular fluctuations remain (p2p 0.05 m/s
around 0.26 m/s). The true nonlocal length of cornstarch (a few particle sizes, ~0.1 mm) is in that small-ell regime, so whether
an unconfined ball oscillates in this model is still open. (Without any ell, the unresolved axisymmetric runs in 15-20 cm
containers do oscillate irregularly, 2.7-2.9 Hz, p2p 0.14-0.15 m/s, but they are not grid-converged.)

Parameter sensitivity (main case v2, h = 2.5 mm): gamma0 = 0.05 / 0.1 / 0.2 -> 5.4 / 4.2 / 3.1 Hz (gamma0 sets the period,
f ~ gamma0^-0.4); t_r = 0.48 s -> 4.1 Hz and t_r -> infinity (eta_s = 1 case) -> unchanged: the time-based relaxation does not.
Richards et al. only bound gamma0 = O(0.1), so the predicted frequency inherits that uncertainty.

## v3: cross-method agreement, finite volume vs lattice Boltzmann (2026-12-14 ~05:50)

The same planar case in two independent codes: cylinder R = 2 cm in a 12 cm channel (half channel, symmetry plane),
phi = 0.458, cylinder density 2600 kg/m^3 (mu = 1.2566 kg/m), eta_s = 1 mPa s, cap 1e5 eta_s, start from rest,
with the nonlocal length ell = 2 mm (f_hat of the stress smoothed over ell in the fluid, zero flux at the body and walls).

| code | resolution | frequency (Hz) | mean U (m/s) | peak-to-peak (m/s) |
|---|---|---|---|---|
| finite volume (this folder) | h = 2.0 mm | 3.57 | 0.110 | 0.196 |
| finite volume (this folder) | h = 1.0 mm | 3.81 | 0.109 | 0.192 |
| lattice Boltzmann (`../2d-lbm/pinned/`) | R/dx = 20, 40, 60 | 4.00 | ~0.09 | ~0.16 |

Both give the same sawtooth limit cycle (slow acceleration, sudden braking) and the same mechanism: a jammed band
bridges the cylinder to the channel walls. Each code is grid-converged on its own, and they agree within ~5 % in
frequency and ~20 % in mean speed. Without ell the two codes disagree completely (FV: 8.7 Hz, p2p 0.015 m/s;
LBM: irregular 2-3.7 Hz drops): the local model is not well posed at the grid scale, the regularised one is.
Open: with ell the oscillation needs the jammed band to reach the wall (axisymmetric, container radius 15 cm: nearly steady).

## v2 (main): consistent parameters, grid-, time-step- and cap-checked (2026-12-14 04:15)

Run `es6_h1.25_phi0.460_mu0.05`: axisymmetric, Richards et al. 2019 cornstarch fit WITH ITS OWN SOLVENT
(eta_s = 6 mPa s, 50 wt% glycerol-water; the fit parameters phi_m, phi_0, sigma*, beta were obtained with it),
phi = 0.460 (just above phi_m = 0.457), mu = 50 g, ball R = 2 cm, container radius 6 cm, h = 1.25 mm,
t_r = 0.24 s, gamma0 = 0.1, eta cap 1e5 eta_s, start from rest.

Second half (1.5-3 s): sustained stop-go oscillation, U between ~0.025 and ~0.12 m/s, mean 0.071 m/s,
peak-to-peak 0.106 m/s, 3.8 Hz. Mechanism visible in the f snapshots: a jammed (f -> 1) band grows from the
sides of the ball to the container wall, brakes the ball, and collapses.

Sensitivity (same case unless stated; frequency / peak-to-peak / mean):
| change | Hz | p2p (m/s) | mean (m/s) |
|---|---|---|---|
| h = 2.5 mm (es6_phi0.460_mu0.05) | 4.2 | 0.096 | 0.082 |
| h = 1.25 mm (this run) | 3.8 | 0.106 | 0.071 |
| h = 0.625 mm (es6_h0.625, 2.5 s) | 3.2-3.4 | 0.103 | 0.067 |
| h = 2.5, dt_max halved | 4.1 | 0.092 | 0.086 |
| h = 2.5, cap 1e4 / 1e6 / 1e7 eta_s | 4.2 / 4.2 / 4.5 | 0.059 / 0.082 / 0.093 | 0.098 / 0.074 / 0.055 |
| h = 2.5, container radius 10 cm | 3.0 | 0.162 | 0.147 |
| h = 2.5, phi = 0.470 | 4.8 | 0.037 | 0.035 |
| h = 2.5, phi = 0.455 | steady | | 0.164 |
Independent check with the body-fitted finite-element solver (`../../2d-fem/`, `docs/fem-continuum.md`), same case,
1/2/4 mm mesh: mean 0.073 m/s, p2p 0.100 m/s, 3.8 Hz (FV h = 1.25 mm: 0.071 / 0.106 / 3.8 Hz). For mu = 20 g: FEM 3.7 Hz,
mean 0.097, p2p 0.053; FV 3.7 Hz, 0.107, 0.052.
Grid convergence (h = 2.5 / 1.25 / 0.625 mm): the amplitude has converged (0.096 / 0.106 / 0.103 m/s), the mean speed
nearly (0.082 / 0.071 / 0.067), the frequency still drifts down by ~10-15 % per halving (4.2 / 3.8 / 3.2-3.4 Hz; at 0.625 mm
3.2 Hz from the mean crossings of only 3 cycles, ~3.4 Hz from the peak spacing). Newtonian drag check at eta = eta(f=0) =
0.242 Pa s (Re ~ 180): terminal U = 0.640 / 0.678 / 0.6825 m/s at h = 2.5 / 1.25 / 0.625 mm (converging to ~0.684), i.e. the
staircase/upwind drag error is ~6.5 % at h = 2.5 mm and ~1 % at h = 1.25 mm. (At eta_s = 1 mPa s, Re ~ 900, it is ~20 % at
h = 2.5 mm, from the FEM comparison.)
The frequency is robust to time step and cap; the mean speed depends on the cap (stiffness of the jammed band).
The container wall takes part in the mechanism (jammed bands bridge to it), but a wider container still oscillates.
Mass dependence (eta_s = 6 mPa s, phi = 0.46, h = 1.25 mm; frequency / p2p / mean): mu = 10 g: 4.1 Hz / 0.036 / 0.106;
20 g: 3.7 / 0.052 / 0.107; 50 g: 3.8 / 0.106 / 0.071; 100 g: 4.4 / 0.105 / 0.072; 200 g: 4.3 / 0.081 / 0.081.
Compared with von Kann et al. (Fig. 6): like the experiment, the frequency hardly depends on the mass (experiment: -20 % for
2x mass) and the amplitude grows with mass up to ~50 g; unlike it, the model oscillates already at 10 g (experiment: only
above ~47 g) and the mean speed does not grow with mass (experiment 0.5 -> 0.9 m/s): in the model the jammed region sets the drag.
Not yet matching the experiment (von Kann: ~40-47 Hz, 0.5-0.9 m/s): this is a proof of concept of the mechanism.

## v1: first oscillation (2026-12-14 02:45), superseded

Run `sweep_phi0.460_mu0.02`: eta_s = 1 mPa s (water, inconsistent with the Richards fit), mu = 20 g, h = 2.5 mm:
7.0 Hz, p2p 0.052 m/s, mean 0.285 m/s. NOT robust: the frequency depends on the viscosity cap
(1e4: steady; 1e5: 7 Hz; 1e6: 4.6 Hz; 1e7: 2.4 Hz; 1e8: no clear oscillation) and the amplitude on the grid
(h = 1.25 mm: 6.1 Hz, p2p 0.016). At eta_s = 1 mPa s the low-f state has Re ~ 700 and sub-mm boundary layers
that the grid does not resolve.
