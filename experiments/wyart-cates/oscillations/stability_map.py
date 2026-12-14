"""Map where the 0D settling-ball model of kann_richards.py oscillates: stability of the steady settling state.

Run:  uv run stability_map.py
Out:  stability_map.png and stability_map.json, next to this script

Model (as kann_richards.py; Stokes drag, the stress on the suspension = drag / ball area):
    m_eff dv/dt = mu g - 6 pi eta(f) R v,          m_eff = mu + rho V + rho V / 2   (mu: buoyancy-corrected mass)
    df/dt = -(gdot / gamma0 + 1 / t_r) (f - f_hat(sigma)),   gdot = v / R,   sigma = 1.5 eta(f) gdot
Steady state: sigma = mu g / (4 pi R^2), f = f_hat(sigma), v = mu g / (6 pi R eta(f)).
For each (phi, mu): the eigenvalues of the Jacobian at the steady state. Positive real part: no steady settling,
the ball oscillates (limit cycle). For the unstable cases, the script also integrates the limit cycle and gives its frequency.
Parameters: Richards et al. 2019 cornstarch fit, eta_s of water, ball radius 2 cm.
"""
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.integrate import solve_ivp

HERE = Path(__file__).resolve().parent
R, G, RHO = 0.02, 9.81, 1600.0
PHI_M, PHI_0, SIGMA_STAR, BETA, GAMMA0, T_R, ETA_S = 0.457, 0.546, 5.1, 0.94, 0.1, 0.24, 1e-3
VOL = 4 / 3 * np.pi * R**3
PHIS = np.linspace(0.440, 0.470, 31)
MUS = np.geomspace(0.003, 0.5, 30)


def f_hat(s):
    return np.exp(-(SIGMA_STAR / max(s, 1e-12)) ** BETA)


def eta(f, phi, cap=1 - 1e-4):
    x = min(phi / (PHI_M * f + PHI_0 * (1 - f)), cap)
    return ETA_S * (1 - x) ** -2


def rhs(t, y, mu, phi):
    v, f = y
    e = eta(f, phi)
    gd = abs(v) / R
    return [(mu * G - 6 * np.pi * e * R * v) / (mu + 1.5 * RHO * VOL), -(gd / GAMMA0 + 1 / T_R) * (f - f_hat(1.5 * e * gd))]


def steady(mu, phi):
    f = f_hat(mu * G / (4 * np.pi * R**2))
    if phi >= PHI_M * f + PHI_0 * (1 - f):
        return None                                     # jammed at this stress: no steady flow
    return np.array([mu * G / (6 * np.pi * R * eta(f, phi)), f])


def max_growth(mu, phi):
    y = steady(mu, phi)
    if y is None:
        return np.nan, None
    J = np.zeros((2, 2))
    for j in range(2):
        h = np.zeros(2)
        h[j] = 1e-7 * max(abs(y[j]), 1e-6)
        J[:, j] = (np.array(rhs(0, y + h, mu, phi)) - np.array(rhs(0, y - h, mu, phi))) / (2 * h[j])
    return np.linalg.eigvals(J).real.max(), y


def limit_cycle(mu, phi, t_end=3.0):
    y0 = steady(mu, phi) + [0, 0.01]
    sol = solve_ivp(rhs, (0, t_end), y0, args=(mu, phi), method="Radau", max_step=2e-4, rtol=1e-8, atol=1e-10)
    t, v = sol.t, sol.y[0]
    m = t > t_end / 2
    tt, vv = t[m], v[m]
    up = np.where((vv[:-1] < vv.mean()) & (vv[1:] >= vv.mean()))[0]
    freq = (len(up) - 1) / (tt[up[-1]] - tt[up[0]]) if len(up) > 2 else 0.0
    return {"mean": float(vv.mean()), "min": float(vv.min()), "max": float(vv.max()), "freq": float(freq)}


if __name__ == "__main__":
    growth = np.array([[max_growth(mu, phi)[0] for mu in MUS] for phi in PHIS])
    cycles = []
    for phi, mu in [(0.450, 0.01), (0.450, 0.02), (0.455, 0.02), (0.455, 0.05), (0.460, 0.01)]:
        if max_growth(mu, phi)[0] > 0:
            c = limit_cycle(mu, phi)
            c.update(phi=phi, mu=mu)
            cycles.append(c)
            print(f"phi = {phi}, mu = {mu*1e3:.0f} g: limit cycle, mean {c['mean']:.2f} m/s, "
                  f"{c['min']:.2f}-{c['max']:.2f} m/s, {c['freq']:.1f} Hz")
    fig, ax = plt.subplots(figsize=(6, 4.5))
    state = np.where(np.isnan(growth), 2, (growth > 0).astype(float))
    ax.pcolormesh(MUS * 1e3, PHIS, state, cmap=matplotlib.colors.ListedColormap(["#cfe3f5", "#f2a65a", "#999999"]),
                  vmin=-0.5, vmax=2.5, shading="nearest")
    ax.axhline(PHI_M, color="k", ls=":", lw=1)
    ax.text(MUS[0] * 1e3 * 1.1, PHI_M + 0.0004, r"$\phi_m$", fontsize=9)
    ax.set(xscale="log", xlabel=r"buoyancy-corrected mass $\mu$ (g)", ylabel=r"packing fraction $\phi$",
           title="0D settling ball: blue steady, orange oscillating, grey jammed")
    fig.tight_layout()
    fig.savefig(HERE / "stability_map.png", dpi=130)
    (HERE / "stability_map.json").write_text(json.dumps({"phi": PHIS.tolist(), "mu": MUS.tolist(),
                                                         "max_growth_rate": np.nan_to_num(growth, nan=-1e9).tolist(),
                                                         "limit_cycles": cycles}, indent=1) + "\n")
    print("wrote", HERE / "stability_map.png")
