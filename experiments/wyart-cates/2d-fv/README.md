# 2D finite volume: a ball settling in a Wyart-Cates suspension

Question: does a ball that settles in a shear-thickening suspension oscillate, as in von Kann et al., PRE 87, 042301 (2013)?
This is the continuum route of `docs/methods-for-ball-oscillations.md`.

Model: the time-dependent Wyart-Cates model of Richards et al., PRL (2019), eq. 11 (fraction f of frictional contacts,
relaxation by strain and by time t_r), solved in space around the ball, coupled to the Navier-Stokes equations
and to the equation of motion of the ball. The full statement of the model, the frame and the numerics is in the docstring of `ballsolver.py`.

## Files

- `ballsolver.py`: the solver (module). Axisymmetric (a sphere in a cylinder) or planar (a cylinder in a channel).
- `validate_stokes_drag.py`: drag at low Reynolds number against Haberman-Sayre (axi) and Faxen (planar).
- `simulate_settling.py`: one settling run; writes `runs/<name>.json` (time series) and `runs/<name>.npz` (snapshots of f and eta).
- `plot_settling.py`: plots a run and prints the oscillation statistics of its second half.
- `pinned/`: the first run with sustained oscillations, frozen (see `pinned/README.md`).

## Run

    uv run validate_stokes_drag.py 2.5 1.25
    uv run simulate_settling.py --phi 0.46 --mu 0.02 --h 2.5 --t-end 3 --name example
    uv run plot_settling.py runs/example.json

## Validation

The ball is a penalized region (a very large drag inside), on a square grid. With only the grid points inside the radius,
the effective radius is about R - 0.8 h. With the mask radius R + h/2 (`mask_shift = 0.5`), the steady drag at Re = 0.06,
R / Rc = 1/3, is within +2.5 % (h = 2.5 mm) and +0.1 % (h = 1.25 mm) of Haberman-Sayre (K = 2.69), and +2.3 % / +0.2 % of Faxen (planar).

## Main result: consistent parameters (eta_s = 6 mPa s), see `pinned/README.md`

Richards et al. fitted phi_m, phi_0, sigma* and beta for cornstarch in 50 wt% glycerol-water, eta_s = 6 mPa s.
With that solvent (R = 2 cm, container radius 6 cm, mu = 50 g, phi = 0.460) the ball shows a sustained stop-go
oscillation: 3.8 Hz, U between ~0.025 and ~0.12 m/s (h = 1.25 mm). The frequency changes by < 10 % with grid
(2.5 -> 1.25 mm), time step (halved) and viscosity cap (1e4-1e7 eta_s). Mechanism: a jammed band grows from the
sides of the ball to the container wall, brakes the ball, and collapses.

| phi (eta_s = 6 mPa s, h = 2.5 mm, mu = 20 g) | mean U (m/s) | peak-to-peak (m/s) | frequency (Hz) |
|---|---|---|---|
| 0.450, 0.455 | 0.16-0.19 | (transient only) | steady |
| 0.458 | 0.131 | 0.029 | 3.9 |
| 0.460 | 0.115 | 0.039 | 2.3 (h = 1.25 mm: 3.7) |
| 0.462 | 0.093 | 0.029 | 4.0 |
| 0.465 | 0.071 | 0.059 | 2.5 |

## Earlier results with eta_s = 1 mPa s (water; inconsistent with the Richards fit, NOT robust)

At eta_s = 1 mPa s the low-f state has Re ~ 700 and sub-mm boundary layers. The oscillation found there depends on the
viscosity cap (1e4: none; 1e5: 7 Hz; 1e6: 4.6 Hz; 1e7: 2.4 Hz; 1e8: none) and its amplitude on the grid.
A nonlocal length ell = 2.5-5 mm (option `--ell`) removes the thickening entirely, because it smears the thin stress layer.

h = 2.5 mm, 3 s from rest, R = 2 cm, container radius 6 cm, Richards cornstarch parameters, eta_s = 1 mPa s:

| phi | mu (g) | mean U (m/s) | peak-to-peak (m/s) | frequency (Hz) |
|---|---|---|---|---|
| 0.445, 0.450, 0.455 | 10-100 | 0.29-0.95 | < 0.004 | steady |
| 0.460 | 10 | 0.237 | 0.022 | 7.5 |
| 0.460 | 20 | 0.285 | 0.052 | 7.0 |
| 0.460 | 50 | 0.368 | 0.011 | 13.3 |
| 0.460 | 100 | 0.481 | 0.006 | 12.9 |

Only phi > phi_m = 0.457 oscillates: there f -> 1 jams a thin layer in front of the ball, which grows and collapses each cycle.
For comparison, the experiment (von Kann et al. Fig. 6, a 4 cm ball, phi = 0.44 by volume) gives 0.5-0.9 m/s, about 40-47 Hz, peak-to-peak about 0.05-0.1 m/s.
