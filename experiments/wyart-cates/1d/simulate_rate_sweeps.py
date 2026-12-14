# /// script
# dependencies = ["numpy", "scipy"]
# ///
"""Simulate strain-rate sweeps of a 1D Wyart-Cates (WC) model: stress jumps and hysteresis.

Question: what does the stress do if you increase the strain rate step by step, and then decrease it?
The flow is not restarted between two rates. Thus the suspension "remembers" its last state.

Run:  uv run simulate_rate_sweeps.py            (uv installs numpy and scipy)
or:   pip install numpy scipy
      python simulate_rate_sweeps.py
Out:  rate_sweeps.json, next to this script
Next: plot_rate_sweeps.py

Geometry: a gap 0 < y < 1. The wall at y = 0 is at rest. The wall at y = 1 moves with the given velocity U.
          The gap width is 1, so U is also the mean strain rate.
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

OUT = Path(__file__).resolve().parent / "rate_sweeps.json"

# ---- Model parameters
PHI = 0.55                                  # volume fraction: inside the DST range
PHI_0 = 0.64                                # jamming fraction without friction
PHI_M = 0.56                                # jamming fraction with friction
EPS = 1.0                                   # inertia of the fluid (small)
GAMMA0 = 0.1                                # strain that the contacts need to follow a change of the stress

# ---- Runs
SWEEPS = {"ramp": 61, "steps7": 7}          # name of the sweep: number of strain rates
HOLD = 3000                                 # time at each strain rate
N_CELLS = 32                                # cells across the gap
DT = 1.0                                    # time step
START_STRESS = 0.3                          # the friction at the start is f_eq of this low stress


# ---------------------------------------------------------------- model
def viscosity(f):
    phi_j = PHI_0 * (1 - f) + PHI_M * f
    return (1 - PHI / phi_j) ** -2.0


def f_eq(stress):
    return np.exp(-1 / np.maximum(np.abs(stress), 1e-12))


def flow_curve(stress):
    """The steady strain rate for each stress. No simulation."""
    return stress / viscosity(f_eq(stress))


def turning_rates():
    """The two turning points of the S-shape: (rate of the jump down, rate of the jump up)."""
    rate = flow_curve(np.linspace(0.5, 10, 20001))
    back = np.where(np.diff(rate) < 0)[0]                 # here the strain rate decreases when the stress increases
    return float(rate[back[-1] + 1]), float(rate[back[0]])


# ---------------------------------------------------------------- solver
class Gap:
    """The velocity u is on the N + 1 nodes (u[0] = 0 at the fixed wall). The friction f is on the N cells."""

    def __init__(self, rate):
        self.u = np.linspace(0, 1, N_CELLS + 1) * rate
        self.f = np.full(N_CELLS, f_eq(START_STRESS))

    def step(self, rate):
        n, dy = N_CELLS, 1.0 / N_CELLS
        c = DT / (EPS * dy ** 2)
        # 1. momentum: implicit step for u[1] ... u[n], with the viscosity of the last step (tridiagonal system)
        e = viscosity(self.f)
        bands = np.zeros((3, n))
        bands[1, :-1] = 1 + c * (e[:-1] + e[1:])          # diagonal
        bands[0, 1:] = -c * e[1:]                         # above the diagonal
        bands[2, :-2] = -c * e[1:-1]                      # below the diagonal
        bands[1, -1] = 1                                  # moving wall: the velocity is given
        bands[2, -2] = 0
        rhs = self.u[1:].copy()
        rhs[-1] = rate
        self.u[1:] = solve_banded((1, 1), bands, rhs)
        # 2. friction: exact relaxation towards f_eq at the new stress
        gdot = np.diff(self.u) / dy
        target = f_eq(e * gdot)
        self.f = target + (self.f - target) * np.exp(-np.abs(gdot) * DT / GAMMA0)

    def hold(self, rate):
        """Keep one strain rate for the time HOLD. Return the mean wall stress of the second half."""
        stress = []
        for i in range(round(HOLD / DT)):
            self.step(rate)
            if i % 10 == 0:
                stress.append(viscosity(self.f[-1]) * (self.u[-1] - self.u[-2]) * N_CELLS)
        return float(np.mean(stress[len(stress) // 2:]))


# ---------------------------------------------------------------- all runs
if __name__ == "__main__":
    rate_down, rate_up = turning_rates()
    print(f"flow curve: jump up at the rate {rate_up:.5f}, jump down at the rate {rate_down:.5f}")
    curve_stress = np.linspace(0.3, 20, 2000)
    result = {
        "phi": PHI,
        "turning_rates": {"down": rate_down, "up": rate_up},
        "flow_curve": {"stress": curve_stress.tolist(), "rate": flow_curve(curve_stress).tolist()},
        "sweeps": {},
    }
    for name, n_rates in SWEEPS.items():
        rates = np.linspace(0.8 * rate_down, 1.2 * rate_up, n_rates)
        gap = Gap(rates[0])
        stress_up = [gap.hold(r) for r in rates]                      # increase the rate
        stress_down = [gap.hold(r) for r in rates[::-1]][::-1]        # decrease it, without a restart
        result["sweeps"][name] = {"rate": rates.tolist(), "stress_up": stress_up, "stress_down": stress_down}
        print(f"{name}: {n_rates} rates up and down, done")
    OUT.write_text(json.dumps(result, indent=1) + "\n")
    print("wrote", OUT)
