# /// script
# dependencies = ["numpy", "scipy"]
# ///
"""Simulate the steady states of a 1D Wyart-Cates (WC) model at a constant wall stress.

Question: does the time-dependent solver come back to the known steady flow curve?
Each run starts 5 % away from the steady strain rate. Then the solver runs until the flow is steady.

Run:  uv run simulate_solver_steady.py          (uv installs numpy and scipy)
or:   pip install numpy scipy
      python simulate_solver_steady.py
Out:  solver_steady.json, next to this script
Next: plot_solver_steady.py

Geometry: a gap 0 < y < 1. The wall at y = 0 is at rest. The wall at y = 1 carries the constant stress S.
Units:    stress in sigma* (onset stress), viscosity in eta_s (solvent), time in eta_s / sigma*, length in H (gap).
Equations:
    momentum    eps du/dt = d(sigma)/dy,    sigma = eta(f) gdot,    gdot = du/dy
    viscosity   eta(f) = (1 - phi / phi_J(f))^-2,    phi_J(f) = phi_0 (1 - f) + phi_m f
    friction    df/dt = |gdot| / gamma0 (f_eq(sigma) - f),    f_eq(sigma) = exp(-1 / sigma)
Parameters phi_0, phi_m, the exponent 2 and f_eq: model curves in Fig. 5 of Hermes et al., J. Rheol. 60, 905 (2016).
(These are not the values of their fit to the cornstarch data.)
"""
import json
from pathlib import Path

import numpy as np
from scipy.linalg import solve_banded

OUT = Path(__file__).resolve().parent / "solver_steady.json"

# ---- Model parameters
PHI_0 = 0.64                                # jamming fraction without friction
PHI_M = 0.56                                # jamming fraction with friction
EPS = 1.0                                   # inertia of the fluid (small)
GAMMA0 = 0.1                                # strain that the contacts need to follow a change of the stress

# ---- Runs
PHIS = (0.50, 0.55)                         # volume fractions
STRESSES = np.geomspace(0.2, 20, 13)        # wall stresses S
START = 1.05                                # start at 1.05 times the steady strain rate
N_CELLS = 32                                # cells across the gap
DT = 0.5                                    # time step
T_END = 6000                                # duration of each run


# ---------------------------------------------------------------- model
def viscosity(f, phi):
    phi_j = PHI_0 * (1 - f) + PHI_M * f
    return (1 - phi / phi_j) ** -2.0


def f_eq(stress):
    return np.exp(-1 / np.maximum(np.abs(stress), 1e-12))


def flow_curve(phi, stress):
    """The known answer: the steady strain rate for each stress. No simulation."""
    return stress / viscosity(f_eq(stress), phi)


# ---------------------------------------------------------------- solver
def simulate(phi, stress):
    """Run the gap at a constant wall stress. Return the strain rate at the end.

    The velocity u is on the N + 1 nodes (u[0] = 0 at the fixed wall). The friction f is on the N cells.
    """
    n, dy = N_CELLS, 1.0 / N_CELLS
    u = np.linspace(0, 1, n + 1) * flow_curve(phi, stress) * START
    f = np.full(n, f_eq(stress))
    c = DT / (EPS * dy ** 2)
    c_wall = 2 * DT / (EPS * dy)                          # half a cell at the moving wall
    for _ in range(round(T_END / DT)):
        # 1. momentum: implicit step for u[1] ... u[n], with the viscosity of the last step (tridiagonal system)
        e = viscosity(f, phi)
        bands = np.zeros((3, n))
        bands[1, :-1] = 1 + c * (e[:-1] + e[1:])          # diagonal
        bands[0, 1:] = -c * e[1:]                         # above the diagonal
        bands[2, :-2] = -c * e[1:-1]                      # below the diagonal
        bands[1, -1] = 1 + c_wall * e[-1] / dy            # moving wall: the stress is given
        bands[2, -2] = -c_wall * e[-1] / dy
        rhs = u[1:].copy()
        rhs[-1] += c_wall * stress
        u[1:] = solve_banded((1, 1), bands, rhs)
        # 2. friction: exact relaxation towards f_eq at the new stress
        gdot = np.diff(u) / dy
        target = f_eq(e * gdot)
        f = target + (f - target) * np.exp(-np.abs(gdot) * DT / GAMMA0)
    return u[-1]                                          # wall velocity / gap width (= 1)


# ---------------------------------------------------------------- all runs
if __name__ == "__main__":
    curve_stress = np.geomspace(0.15, 25, 400)
    result = {}
    for phi in PHIS:
        rates = [float(simulate(phi, s)) for s in STRESSES]
        exact = flow_curve(phi, STRESSES)
        error = float(np.max(np.abs(np.array(rates) / exact - 1)))
        result[f"{phi:.2f}"] = {
            "solver": {"stress": STRESSES.tolist(), "rate": rates},
            "flow_curve": {"stress": curve_stress.tolist(), "rate": flow_curve(phi, curve_stress).tolist()},
            "max_relative_error": error,
        }
        print(f"phi = {phi:.2f}: largest relative error {error:.1e}")
    OUT.write_text(json.dumps(result, indent=1) + "\n")
    print("wrote", OUT)
