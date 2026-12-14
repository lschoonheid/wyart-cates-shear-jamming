"""Wyart-Cates (WC) surrogate fluid on the LBM grid: model functions and the f-field kernel. Not a script.

Model (SI units; Richards et al., PRL 122, 2019, Eqs. 1-3 and 11; Wyart & Cates, PRL 112, 2014):
    eta(f)      = eta_s (1 - x)^-2,   x = min(phi / phi_J(f), x_cap),   phi_J(f) = phi_m f + phi_0 (1 - f)
    f_hat(s)    = exp(-(sigma* / s)^beta),   s = eta(f) gdot   (local shear stress),  gdot = sqrt(2 D:D)
    df/dt + u . grad f = -(gdot / gamma0 + 1 / t_r) (f - f_hat)
Numerics of the f step (operator split, explicit, one LBM step):
    1. advection: finite volume, MUSCL reconstruction with minmod limiter, face velocity = mean of the two
       nodes, no flux through walls and the disc, zero gradient at the open top. Advective form
       (the term f div u is added back), because the LBM velocity is only nearly divergence-free.
    2. relaxation: EXACT exponential over dt with f_hat and the rate frozen during the step.
    3. tau_plus = 3 nu_lattice(eta(f)) + 1/2 for the next LBM step (f is a state variable: no implicit loop).
"""
import numpy as np
from numba import njit, prange

from lbm_core import is_solid

# index of the parameter vector passed to the kernel
P_ETA_S, P_PHI, P_PHI_M, P_PHI_0, P_XCAP, P_SIG, P_BETA, P_G0, P_TR, P_DT, P_NUCONV = range(11)


def params_vector(eta_s, phi, phi_m, phi_0, eta_max, sigma_star, beta, gamma0, t_r, dt, rho, dx):
    x_cap = 1 - np.sqrt(eta_s / eta_max) if eta_max < np.inf else 1.0
    return np.array([eta_s, phi, phi_m, phi_0, x_cap, sigma_star, beta, gamma0, t_r, dt, dt / (rho * dx * dx)])


def viscosity(f, p):
    phij = p[P_PHI_M] * f + p[P_PHI_0] * (1 - f)
    x = np.minimum(p[P_PHI] / phij, p[P_XCAP])
    return p[P_ETA_S] * (1 - x) ** -2


@njit(inline="always")
def _eta(f, p):
    phij = p[P_PHI_M] * f + p[P_PHI_0] * (1.0 - f)
    x = p[P_PHI] / phij
    if x > p[P_XCAP]:
        x = p[P_XCAP]
    return p[P_ETA_S] / ((1.0 - x) * (1.0 - x))


@njit(inline="always")
def _minmod(a, b):
    if a * b <= 0.0:
        return 0.0
    return a if abs(a) < abs(b) else b


@njit(inline="always")
def _valid(i, j, nx, ny, xc, yc, r2):
    return 0 <= i < nx and 0 <= j < ny and not is_solid(i, j, xc, yc, r2)


@njit(inline="always")
def _val(phi, i, j, nx, ny, xc, yc, r2, fallback):
    if _valid(i, j, nx, ny, xc, yc, r2):
        return phi[j, i]
    return fallback


@njit(inline="always")
def _face(phi, ux, uy, i, j, di, dj, nx, ny, xc, yc, r2):
    """Velocity and upwind MUSCL value of f at the face between (i, j) and (i + di, j + dj)."""
    ni, nj = i + di, j + dj
    p0 = phi[j, i]
    if nj >= ny:                                  # open top: outflow / zero-gradient inflow
        return uy[j, i], p0
    if not _valid(ni, nj, nx, ny, xc, yc, r2):   # wall or disc: no flux
        return 0.0, p0
    if di != 0:
        uf = 0.5 * (ux[j, i] + ux[nj, ni])
    else:
        uf = 0.5 * (uy[j, i] + uy[nj, ni])
    p1 = phi[nj, ni]
    if uf >= 0.0:
        pu = _val(phi, i - di, j - dj, nx, ny, xc, yc, r2, p0)
        return uf, p0 + 0.5 * _minmod(p0 - pu, p1 - p0)
    pd = _val(phi, ni + di, nj + dj, nx, ny, xc, yc, r2, p1)
    return uf, p1 - 0.5 * _minmod(pd - p1, p1 - p0)


@njit(parallel=True, fastmath=True, cache=True)
def advect_relax(phi, out, ux, uy, gdot, xc, yc, R, p, tau_p):
    """One step of the f equation (lattice units for u and gdot, dt = 1 lattice step), then tau_plus."""
    ny, nx = phi.shape
    r2 = R * R
    dt = p[P_DT]
    tau0 = 3.0 * _eta(0.0, p) * p[P_NUCONV] + 0.5
    for j in prange(ny):
        for i in range(nx):
            if is_solid(i, j, xc, yc, r2):
                out[j, i] = 0.0
                tau_p[j, i] = tau0
                continue
            ue, fe = _face(phi, ux, uy, i, j, 1, 0, nx, ny, xc, yc, r2)
            uw, fw = _face(phi, ux, uy, i, j, -1, 0, nx, ny, xc, yc, r2)
            un, fn = _face(phi, ux, uy, i, j, 0, 1, nx, ny, xc, yc, r2)
            us, fs = _face(phi, ux, uy, i, j, 0, -1, nx, ny, xc, yc, r2)
            # outward normal fluxes: east/north faces +, west/south faces with the sign of -u
            net = ue * fe - uw * fw + un * fn - us * fs
            div = ue - uw + un - us
            fv = phi[j, i] - (net - phi[j, i] * div)
            if fv < 0.0:
                fv = 0.0
            elif fv > 1.0:
                fv = 1.0
            eta = _eta(fv, p)
            g = gdot[j, i] / dt                                       # physical shear rate
            s = eta * g
            fhat = np.exp(-(p[P_SIG] / s) ** p[P_BETA]) if s > 1e-12 else 0.0
            rate = g / p[P_G0] + 1.0 / p[P_TR]
            fv = fhat + (fv - fhat) * np.exp(-rate * dt)
            out[j, i] = fv
            tau_p[j, i] = 3.0 * _eta(fv, p) * p[P_NUCONV] + 0.5
