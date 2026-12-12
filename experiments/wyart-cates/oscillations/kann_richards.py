import numpy as np
from scipy.integrate import solve_ivp
import matplotlib.pyplot as plt

p = dict(
    m_ball=0.1,  # ball mass
    R=0.02,  # ball radius
    g=9.81,
    rho=1600.0,  # suspension density
    eta_s=1e-3,  # solvent viscosity
    phi=0.46,  # suspension volume fraction
    phi_mu=0.457,  # frictional jamming
    phi_0=0.546,  # frictionless jamming
    sigma_star=5.1,  # onset stress
    beta=0.94,  # exponent in WC model
    gamma_0=0.1,  # relaxation strain
    t_r=0.24,  # relaxation time
)


def steady_f(sigma, p):
    sigma = max(abs(sigma), 1e-12)  # to avoid dividing by zero when v=0
    return np.exp(-((p["sigma_star"] / sigma) ** p["beta"]))


def viscosity(f, p):
    phi_J = p["phi_mu"] * f + p["phi_0"] * (1 - f)
    x = min(p["phi"] / phi_J, 0.999999)  # so viscosity is 0 when phi > phi_J (jamming)
    return p["eta_s"] * (1 - x) ** (-2)


def relax_model(t, y, p):
    vol = 4 / 3 * np.pi * p["R"] ** 3  # sphere volume
    m_eff = (
        p["m_ball"] + 0.5 * vol * p["rho"]
    )  # also in Kann's paper (it's a classical potential flow result)

    v, f = y
    gamma_dot = abs(v) / p["R"]
    eta = viscosity(f, p)

    drag = 6 * np.pi * eta * p["R"] * v
    bouyant_weight = (p["m_ball"] - vol * p["rho"]) * p["g"]
    sigma_m = eta * gamma_dot * 1.5  # material stress = drag/ surface area (4 pi r^2)

    dvdt = (bouyant_weight - drag) / m_eff
    dfdt = -(gamma_dot / p["gamma_0"] + 1 / p["t_r"]) * (f - steady_f(sigma_m, p))

    return [dvdt, dfdt]


def steady_state(p):
    vol = 4 / 3 * np.pi * p["R"] ** 3
    bouyant_weight = (p["m_ball"] - vol * p["rho"]) * p["g"]

    f_0 = steady_f(bouyant_weight * 0.25 / (np.pi * p["R"] ** 2), p)
    v_0 = bouyant_weight / (6 * np.pi * p["R"] * viscosity(f_0, p))

    return v_0, f_0


v_0, f_0 = steady_state(p)
sol = solve_ivp(
    relax_model, (0, 2), [v_0, f_0 + 0.01], args=(p,), method="Radau", max_step=1e-3
)  # implicit solver

plt.plot(sol.t, sol.y[0])
plt.show()
