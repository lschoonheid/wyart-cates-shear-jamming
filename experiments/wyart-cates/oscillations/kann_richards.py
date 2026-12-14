import numpy as np
from scipy.integrate import solve_ivp
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
from matplotlib.patches import Patch
from pathlib import Path

out = Path(__file__).parent / "figures"
out.mkdir(exist_ok=True)

r = 0.02
rho_ball = 8000


# def convert_phi(phi_weight):
#     w = phi_weight
#     rho_p = 1550
#     rho_f = 1130
#     return (w / rho_p) / (w / rho_p + (1 - w) / rho_f)


# the model values taken from Richards' paper are: onset stress; frictional and fricitonless jamming;
# beta; relaxation strain; relaxation time;
p = dict(
    m_ball=4 / 3 * np.pi * r**3 * rho_ball,  # ball mass
    R=r,  # ball radius
    g=9.81,
    rho=1300.0,  # suspension density
    eta_s=5.6e-3,  # solvent viscosity
    phi=0.54,  # suspension volume fraction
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
    x = min(
        p["phi"] / phi_J, 0.999999
    )  # cap: when jammed (phi >= phi_J) eta stays finite, about 1e12 eta_s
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


def jacobian(p):
    v_0, f_0 = steady_state(p)

    phi_J = p["phi_mu"] * f_0 + p["phi_0"] * (1 - f_0)
    vol = 4 / 3 * np.pi * p["R"] ** 3  # sphere volume
    m_eff = p["m_ball"] + 0.5 * vol * p["rho"]
    steady_eta = viscosity(f_0, p)
    gamma_dot = abs(v_0) / p["R"]
    sigma_m = (
        steady_eta * gamma_dot * 1.5
    )  # material stress = drag/ surface area (4 pi r^2)

    # the following is the computation of some coefficient needed to compute Jacobian.
    # Jacobian is: ((-a, -abv), (cd/v, -d+bcd))
    a = 6 * np.pi * p["R"] * steady_eta / m_eff
    b = 2 * (p["phi_0"] - p["phi_mu"]) * p["phi"] / (phi_J**2 - p["phi"] * phi_J)
    c = f_0 * p["beta"] * (p["sigma_star"] / sigma_m) ** p["beta"]
    d = gamma_dot / p["gamma_0"] + 1 / p["t_r"]

    trace = -a + d * (b * c - 1)
    det = a * d

    return (
        trace,
        det,
        b * c,
    )  # from computation: bc<0 shear thinning; 0<bc<1 CST; bc>1 DST


# function that returns kind of stable node reached by parameter setting
# -1: floats; 0: jammed; 1: stable node; 2: stable spiral; 3: unstable node; 4: unstable spiral
# note that fixed node cannot be saddle point, because det>0
def classify(p):
    vol = 4 / 3 * np.pi * p["R"] ** 3  # sphere volume
    if p["m_ball"] <= p["rho"] * vol:
        return -1, np.nan, np.nan

    v_0, f_0 = steady_state(p)
    phi_J = p["phi_mu"] * f_0 + p["phi_0"] * (1 - f_0)
    if p["phi"] >= phi_J:
        return 0, np.nan, np.nan
    trace, det, region = jacobian(p)
    osc = 4 * det > trace**2
    kind = [1, 2] if trace < 0 else [3, 4]  # stable or unstable
    kind = kind[1] if osc else kind[0]  # spiral or node
    frequency = np.nan
    if osc:
        frequency = np.sqrt(4 * det - trace**2) * 0.25 / np.pi
    return kind, frequency, region


# figures
# 1. stability map depending on (mass, phi), as the other params are defined in Richard's paper
# it separates the space in jammed, stable node, stable spiral, ...
# + frequency heatmap
masses = np.linspace(0.045, 0.3, 300)
phis = np.linspace(0.44, 0.462, 600)

stability = np.array(
    [[classify(dict(p, m_ball=m, phi=phi)) for phi in phis] for m in masses]
)
kind, freq, region = np.moveaxis(stability, -1, 0)

colors = ["lightgrey", "black", "tab:blue", "tab:cyan", "tab:red", "tab:orange"]
labels = [
    "floats",
    "jammed",
    "stable node",
    "stable spiral",
    "unstable node",
    "oscillation",
]


fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5), sharey=True)

# --- left: stability map ---
ax1.pcolormesh(
    phis,
    masses * 1e3,
    kind,
    cmap=ListedColormap(colors),
    vmin=-1.5,
    vmax=4.5,
    shading="auto",
)
ax1.contour(phis, masses * 1e3, region, levels=[1], colors="k", linestyles="--")
ax1.legend(
    handles=[Patch(color=c, label=l) for c, l in zip(colors, labels)], fontsize=8
)
ax1.set_xlabel("φ (Richards scale)")
ax1.set_ylabel("ball mass [g]")
ax1.set_title("Stability")

# --- right: frequency of all spirals (damped + growing) ---
ax2.set_facecolor("lightgrey")  # grey = no oscillation
f_osc = np.ma.masked_where(~np.isin(kind, [2, 4]), freq)
pc = ax2.pcolormesh(phis, masses * 1e3, f_osc, cmap="Oranges", shading="auto")
fig.colorbar(pc, ax=ax2, label="frequency [Hz]")

# solid line = Hopf boundary (damped | sustained)
ax2.contour(phis, masses * 1e3, (kind == 4).astype(float), levels=[0.5], colors="k")
ax2.contour(phis, masses * 1e3, region, levels=[1], colors="k", linestyles="--")
ax2.set_xlabel("φ (Richards scale)")
ax2.set_title("Oscillation frequency (damped and sustained)")

fig.suptitle(f"R = {r*100:.0f} cm, σ* = {p['sigma_star']} Pa")
plt.tight_layout()
fig.savefig(out / "stability_map.png", dpi=300, bbox_inches="tight")
plt.close(fig)

# 2. different initial conditions to see difference impact-like vs small perturbation from steady state
# It shows v over t and f over t side by side
# + phase space

q = dict(p, phi=0.454, m_ball=0.060)
v_0, f_0 = steady_state(q)
inits = {
    "small kick": [1.01 * v_0, f_0],
    "impact, f steady": [1.5, f_0],
    "impact, jammed": [1.5, 1.0],
    "slow, no contacts": [0.3 * v_0, 0.0],
}

fig = plt.figure(figsize=(12, 6))
ax_v = fig.add_subplot(2, 2, 1)
ax_f = fig.add_subplot(2, 2, 3, sharex=ax_v)
ax_pp = fig.add_subplot(1, 2, 2)

for (name, y0), col in zip(inits.items(), plt.cm.tab10.colors):
    sol = solve_ivp(relax_model, (0, 3), y0, args=(q,), method="Radau", max_step=1e-4)
    ax_v.plot(sol.t, sol.y[0], color=col, label=name)
    ax_f.plot(sol.t, sol.y[1], color=col)
    ax_pp.plot(sol.y[0], sol.y[1], color=col, lw=0.8)
    ax_pp.plot(*y0, "o", color=col)  # start point

ax_pp.plot(v_0, f_0, "k*", ms=12, label="fixed point")
ax_v.set_ylabel("v [m/s]")
ax_v.legend(fontsize=8)
ax_f.set_ylabel("f")
ax_f.set_xlabel("t [s]")
ax_pp.set_xlabel("v [m/s]")
ax_pp.set_ylabel("f")
ax_pp.legend(fontsize=8)
kind_q, freq_q, _ = classify(q)
fig.suptitle(f"φ = {q['phi']}, m = {q['m_ball']*1e3:.0f} g  —  {labels[int(kind_q) + 1]}, linear frequency {freq_q:.1f} Hz")
plt.tight_layout()
fig.savefig(out / "impact_vs_perturb.png", dpi=300, bbox_inches="tight")
plt.close(fig)
