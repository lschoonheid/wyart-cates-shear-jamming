# steady flow
create the simulation data:
python simulate_solver_steady.py


plot the results:
python plot_solver_steady.py

this 1D numerical simulation actually reproduce the figure of Wyart's paper
with 1D geomertry. noticeably, only the circle dots are the simulation,
the curve is simply used to indicate how WC model looks like.

physical world:
think of gravity or pressure sets the stress, as in pipe flow,
and when the stress changes, you can see the strain rate changes SMOOTHLY accordingly.
(SMOOTHLY compares to the jumps, see below)

# rate sweeping
similar execution for strain rate sweeping.

same geometry as the steady flow above, but it shows another physics scenario based on WC model:

a motor with speed change provides strain rate, and such strain rate increase/descrease when the speed is low/high, the motor can feel the pressure jumping to high/low suddenly.


