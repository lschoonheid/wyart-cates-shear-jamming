# 1D: simulations of a sheared gap

Geometry of the two simulations: a suspension between two parallel walls. One wall is at rest, the other wall moves.

## Steady flow

Make the simulation data, then plot the results:

    python simulate_solver_steady.py
    python plot_solver_steady.py

This simulation gives S-shaped flow curves, as in Fig. 1 of Wyart and Cates (WC).
It does not reproduce that figure exactly: the axis shows the shear stress, not the pressure,
and the parameters and the friction function f are different (see the script).
Only the circles are simulation results. The lines are the steady flow curves of the WC model (formula).

Physical world: the stress is given, for example by a constant weight that pulls the wall.
When the stress changes, the strain rate changes SMOOTHLY (compare with the jumps below).
In the S-shaped part, the strain rate decreases when the stress increases.

## Rate sweeps

    python simulate_rate_sweeps.py
    python plot_rate_sweeps.py

The geometry is the same, but the physical scenario is different: a motor sets the strain rate.
When the motor speed increases, the shear stress suddenly jumps up at a critical strain rate.
When the motor speed decreases, the stress jumps down at a lower critical strain rate. This is hysteresis.
