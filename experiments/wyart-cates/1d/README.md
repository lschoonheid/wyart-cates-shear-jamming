# 1D: simulations of a sheared gap

Geometry of the two simulations: a suspension between two parallel walls. One wall is at rest, the other wall moves.

## Source of the parameters

The parameters are from Fig. 5 of Hermes et al., J. Rheol. 60, 905 (2016) (https://arxiv.org/abs/1511.08011).
The caption gives phi_m = 0.56, phi_0 = 0.64 (there: phi_RCP) and beta = 1. The main text gives the exponent 2 (there: alpha).

## Comparison with Hermes et al., Fig. 5(b)

Our 1D simulation reproduces the WC flow curve for phi = 0.55 of their Fig. 5(b), after a rescale by the stress ratio mu(phi).
Fig. 5(b) shows the shear stress as a function of the shear rate. It is the steady WC formula, not a simulation.

- Units: they divide by the onset pressure p*, we divide by the onset stress sigma* = mu p*.
  Our plots are not rescaled. To compare, multiply our two axes by mu(0.55), approximately 0.35 (read from their Fig. 5(c)).
- Source of mu(phi): the empirical formula of Boyer et al., from measurements on frictional spheres.
  Hermes et al. use it with phi_m = 0.56.
- Check: our turning points (strain rate 0.0100 and 0.0091) become 0.0035 and 0.0032.
  This agrees with Fig. 5(b), as far as we can read the figure by eye.
- Our curve for phi = 0.50 is not in Fig. 5(b). It is in Fig. 5(a), which shows the viscosity. We do not plot the viscosity.

## Steady flow

Make the simulation data, then plot the results:

    uv run simulate_solver_steady.py
    uv run plot_solver_steady.py

This simulation gives S-shaped flow curves, as in Fig. 1 of Wyart and Cates (WC).
It does not reproduce that figure exactly: the axis shows the shear stress, not the pressure,
and the parameters and the friction function f are different (see the script).
Only the circles are simulation results. The lines are the steady flow curves of the WC model (formula).

Physical world: the stress is given, for example by a constant weight that pulls the wall.
When the stress changes, the strain rate changes SMOOTHLY (compare with the jumps below).
In the S-shaped part, the strain rate decreases when the stress increases.

## Rate sweeps

    uv run simulate_rate_sweeps.py
    uv run plot_rate_sweeps.py

The geometry is the same, but the physical scenario is different: a motor sets the strain rate.
When the motor speed increases, the shear stress suddenly jumps up at a critical strain rate.
When the motor speed decreases, the stress jumps down at a lower critical strain rate. This is hysteresis.
