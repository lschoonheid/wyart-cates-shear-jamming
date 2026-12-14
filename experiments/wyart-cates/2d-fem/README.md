# 2D FEM: a ball settling in a Wyart-Cates suspension (axisymmetric finite elements)

An independent cross-check of the finite-volume solver in `../2d-fv/`: the same model, frame and boundary conditions,
but a body-fitted triangle mesh (gmsh), Taylor-Hood P2-P1 elements (scikit-fem) and a consistent reaction force on the ball.
Write-up with the results: `docs/fem-continuum.md` (repository root).

## Files

- `femsolver.py`: the solver (module). Its docstring states the model, the numerics and the ball equation.
- `validate_stokes_drag.py`: Newtonian Stokes drag of a sphere in a cylinder vs Haberman & Sayre. Out: `validate_stokes_drag.json`.
- `simulate_settling.py`: one settling run. Out: `runs/<name>.json` (time series), `runs/<name>.npz` (mesh, snapshots of f).
- `plot_settling.py`: U(t), f near the ball, spectrum and snapshots of f. Out: `runs/<name>.png`.
- `compare_fv.py`: FEM vs FV (`../2d-fv/runs/`). Out: `compare_fv.png`, `compare_fv.json`, a Markdown table.

## Run

    uv run validate_stokes_drag.py
    uv run simulate_settling.py --phi 0.460 --mu 0.02 --t-end 3 --name phi0.460_mu0.02
    uv run plot_settling.py runs/phi0.460_mu0.02.json
    uv run compare_fv.py

Options of `simulate_settling.py`: mesh sizes (`--h-ball --h-near --h-far`, mm), `--dt-max`, `--eta-max` (cap of eta / eta_s),
`--ell` (nonlocal length, mm), `--no-supg`. One run of 3 s on the default mesh (5000 triangles, 23 000 unknowns) takes about
1.5 h on one thread (one sparse LU per time step of 0.5 ms).

## Note on the ball equation

With a body-fitted ball (a hole in the mesh) the ball equation is (mu + rho V) dU/dt = mu g - F, with F the force of the fluid
on the ball surface in the ball frame. The FV code writes mu dU/dt = mu g - F_pen, but its penalisation force also holds the
fluid inside the ball against the fictitious force, F_pen = F + rho V dU/dt: the same equation. See the docstring of `femsolver.py`.
