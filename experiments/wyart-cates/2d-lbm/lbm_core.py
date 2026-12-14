"""Shared lattice Boltzmann (LBM) kernels for the scripts in this folder. Not a script.

Lattice: D2Q9, lattice units (dx = dt = 1, reference density 1, c_s^2 = 1/3).
Grid:    array index [j, i], j = row (y, upward), i = column (x). Node centres at (i + 1/2, j + 1/2).
         Side walls (halfway bounce-back) at x = 0 and x = nx.
Collision: two-relaxation-time (TRT). The symmetric rate sets the viscosity, nu = (tau_plus - 1/2) / 3.
           tau_minus follows from the "magic" parameter Lambda = (tau_plus - 1/2)(tau_minus - 1/2).
           tau_plus is a FIELD: every node can have its own viscosity.
Storage: the arrays hold POST-collision populations. One step = pull-stream + collide, fused.
Cylinder: a rigid disc (centre xc, yc, radius R) without interior fluid. Links that cross its surface use
          moving bounce-back (Ladd 1994):  f_i(x, t+1) = f*_opp(i)(x, t) + 6 w_i rho0 (c_i . U).
          The disc moves only along y with velocity U (lattice units).
Boundaries in y: bottom = moving/stationary wall (halfway bounce-back with a prescribed u_y(x) profile, also
          used as velocity inlet), top = open outlet (populations from above = equilibrium at rho = 1 and the
          local velocity) or periodic (then the bottom is periodic too).
Shear rate: gdot = sqrt(2 S:S) with S from the non-equilibrium second moment (pre-collision),
          S_ab = -3 / (2 rho tau_plus) * sum_i c_ia c_ib (f_i - f_i^eq).
"""
import numpy as np
from numba import njit, prange

CX = np.array([0, 1, 0, -1, 0, 1, -1, -1, 1], dtype=np.int64)
CY = np.array([0, 0, 1, 0, -1, 1, 1, -1, -1], dtype=np.int64)
WT = np.array([4 / 9, 1 / 9, 1 / 9, 1 / 9, 1 / 9, 1 / 36, 1 / 36, 1 / 36, 1 / 36])
OPP = np.array([0, 3, 4, 1, 2, 7, 8, 5, 6], dtype=np.int64)
MIRX = np.array([0, 3, 2, 1, 4, 6, 5, 8, 7], dtype=np.int64)   # mirror of c_k in x

TOP_OUTLET, TOP_PERIODIC = 0, 1


@njit(inline="always")
def is_solid(i, j, xc, yc, r2):
    dx = i + 0.5 - xc
    dy = j + 0.5 - yc
    return dx * dx + dy * dy < r2


@njit(inline="always")
def feq_k(k, rho, ux, uy):
    cu = CX[k] * ux + CY[k] * uy
    return WT[k] * rho * (1.0 + 3.0 * cu + 4.5 * cu * cu - 1.5 * (ux * ux + uy * uy))


def equilibrium(rho, ux, uy):
    """Equilibrium populations, shape (9,) + rho.shape."""
    rho, ux, uy = np.broadcast_arrays(np.asarray(rho, float), np.asarray(ux, float), np.asarray(uy, float))
    f = np.empty((9,) + rho.shape)
    usq = ux * ux + uy * uy
    for k in range(9):
        cu = CX[k] * ux + CY[k] * uy
        f[k] = WT[k] * rho * (1 + 3 * cu + 4.5 * cu * cu - 1.5 * usq)
    return f


@njit(parallel=True, fastmath=True, cache=True)
def stream_collide(fin, fout, tau_p, lam, xc, yc, R, ub, uy_bottom, top_mode, gx, gy,
                   rho_a, ux_a, uy_a, gdot_a, left_sym=False):
    """One fused pull-stream + TRT collision. Writes macroscopic fields (rho, u, gdot) of this step.

    fin, fout : (9, ny, nx) post-collision populations (old, new)
    tau_p     : (ny, nx) symmetric relaxation time per node
    xc, yc, R : disc (lattice units); R <= 0 means no disc
    ub        : disc velocity along y (used in the moving bounce-back)
    uy_bottom : (nx,) wall velocity along y at the bottom plane y = 0 (zeros = resting wall)
    gx, gy    : uniform body force density (Guo forcing, TRT split)
    left_sym  : if True, the left boundary x = 0 is a symmetry plane (halfway specular reflection)
    """
    ny, nx = tau_p.shape
    r2 = R * R if R > 0 else -1.0
    for j in prange(ny):
        fl = np.empty(9)
        for i in range(nx):
            if is_solid(i, j, xc, yc, r2):
                for k in range(9):
                    fout[k, j, i] = 0.0
                rho_a[j, i] = 1.0
                ux_a[j, i] = 0.0
                uy_a[j, i] = ub
                gdot_a[j, i] = 0.0
                continue
            # ---- pull streaming with boundary rules
            for k in range(9):
                si = i - CX[k]
                sj = j - CY[k]
                ko = OPP[k]
                if si < 0 and left_sym:                      # symmetry plane: specular reflection
                    sj2 = j - CY[k]
                    if sj2 < 0 or sj2 >= ny:
                        fl[k] = fin[ko, j, i]
                    elif is_solid(i, sj2, xc, yc, r2):
                        fl[k] = fin[ko, j, i] + 6.0 * WT[k] * CY[k] * ub
                    else:
                        fl[k] = fin[MIRX[k], sj2, i]
                elif si < 0 or si >= nx:                     # side wall at rest
                    fl[k] = fin[ko, j, i]
                elif sj < 0:
                    if top_mode == TOP_PERIODIC:
                        fl[k] = fin[k, ny - 1, si]
                    else:                                    # bottom wall / inlet
                        fl[k] = fin[ko, j, i] + 6.0 * WT[k] * CY[k] * uy_bottom[i]
                elif sj >= ny:
                    if top_mode == TOP_PERIODIC:
                        fl[k] = fin[k, 0, si]
                    else:                                    # open outlet: equilibrium at rho = 1
                        fl[k] = feq_k(k, 1.0, ux_a[j, i], uy_a[j, i])
                elif is_solid(si, sj, xc, yc, r2):   # moving disc
                    fl[k] = fin[ko, j, i] + 6.0 * WT[k] * CY[k] * ub
                else:
                    fl[k] = fin[k, sj, si]
            # ---- moments
            rho = 0.0
            jx = 0.0
            jy = 0.0
            for k in range(9):
                rho += fl[k]
                jx += fl[k] * CX[k]
                jy += fl[k] * CY[k]
            ux = (jx + 0.5 * gx) / rho
            uy = (jy + 0.5 * gy) / rho
            tp = tau_p[j, i]
            wp = 1.0 / tp
            tm = 0.5 + lam / (tp - 0.5)
            wm = 1.0 / tm
            # ---- non-equilibrium stress -> shear rate
            pxx = 0.0
            pyy = 0.0
            pxy = 0.0
            for k in range(9):
                fn = fl[k] - feq_k(k, rho, ux, uy)
                pxx += fn * CX[k] * CX[k]
                pyy += fn * CY[k] * CY[k]
                pxy += fn * CX[k] * CY[k]
            c = -1.5 / (rho * tp)
            sxx = c * pxx
            syy = c * pyy
            sxy = c * pxy
            gdot_a[j, i] = np.sqrt(2.0 * (sxx * sxx + syy * syy + 2.0 * sxy * sxy))
            rho_a[j, i] = rho
            ux_a[j, i] = ux
            uy_a[j, i] = uy
            # ---- TRT collision (+ Guo source split in even/odd parts)
            uf = ux * gx + uy * gy
            for k in range(9):
                ko = OPP[k]
                if ko < k:
                    continue
                fe_k = feq_k(k, rho, ux, uy)
                fe_o = feq_k(ko, rho, ux, uy)
                fp = 0.5 * (fl[k] + fl[ko])
                fm = 0.5 * (fl[k] - fl[ko])
                ep = 0.5 * (fe_k + fe_o)
                em = 0.5 * (fe_k - fe_o)
                cf = CX[k] * gx + CY[k] * gy
                cuu = CX[k] * ux + CY[k] * uy
                sp = WT[k] * (9.0 * cuu * cf - 3.0 * uf) * (1.0 - 0.5 * wp)   # even part of the source
                sm = WT[k] * 3.0 * cf * (1.0 - 0.5 * wm)                      # odd part
                dp = -wp * (fp - ep) + sp
                dm = -wm * (fm - em) + sm
                fout[k, j, i] = fl[k] + dp + dm
                if ko != k:
                    fout[ko, j, i] = fl[ko] + dp - dm


@njit(cache=True)
def disc_link_force(fin, xc, yc, R, left_sym=False):
    """Momentum-exchange force on the disc from the stored post-collision populations.

    Returns (F0x, F0y, Kyy): the force on the disc in the coming streaming step is
    F = F0 - K U, where U is the disc velocity used in the moving bounce-back.
    With left_sym, links that cross the symmetry plane into the mirrored disc are counted too.
    Per link (fluid node x, direction k pulling from the solid node x - c_k):
    F_link = -c_k (2 f*_opp(k)(x) + 6 w_k c_k . U).
    """
    _, ny, nx = fin.shape
    r2 = R * R
    j0 = max(int(yc - R) - 2, 0)
    j1 = min(int(yc + R) + 3, ny)
    i0 = max(int(xc - R) - 2, 0)
    i1 = min(int(xc + R) + 3, nx)
    fx = 0.0
    fy = 0.0
    kyy = 0.0
    for j in range(j0, j1):
        for i in range(i0, i1):
            if is_solid(i, j, xc, yc, r2):
                continue
            for k in range(1, 9):
                si = i - CX[k]
                sj = j - CY[k]
                if left_sym and si < 0:
                    si = -si - 1                              # mirrored node
                if si < 0 or si >= nx or sj < 0 or sj >= ny:
                    continue
                if is_solid(si, sj, xc, yc, r2):
                    fo = fin[OPP[k], j, i]
                    fx -= 2.0 * CX[k] * fo
                    fy -= 2.0 * CY[k] * fo
                    kyy += 6.0 * WT[k] * CY[k] * CY[k]
    return fx, fy, kyy


@njit(cache=True)
def move_disc(fout, rho_a, ux_a, uy_a, xc, yc_old, yc_new, R, ub):
    """Covering / uncovering of nodes when the disc moves from yc_old to yc_new.

    Newly covered fluid nodes give their momentum to the disc; newly uncovered nodes are refilled with the
    equilibrium at the mean density of their fluid neighbours and the disc velocity (they take momentum from it).
    Returns the impulse (along y) on the disc.
    """
    _, ny, nx = fout.shape
    r2 = R * R
    j0 = max(int(min(yc_old, yc_new) - R) - 2, 0)
    j1 = min(int(max(yc_old, yc_new) + R) + 3, ny)
    i0 = max(int(xc - R) - 2, 0)
    i1 = min(int(xc + R) + 3, nx)
    imp = 0.0
    for j in range(j0, j1):
        for i in range(i0, i1):
            was = is_solid(i, j, xc, yc_old, r2)
            now = is_solid(i, j, xc, yc_new, r2)
            if now and not was:
                imp += rho_a[j, i] * uy_a[j, i]
            elif was and not now:
                s = 0.0
                n = 0
                for k in range(1, 9):
                    si = i + CX[k]
                    sj = j + CY[k]
                    if 0 <= si < nx and 0 <= sj < ny and not is_solid(si, sj, xc, yc_old, r2):
                        s += rho_a[sj, si]
                        n += 1
                rho = s / n if n > 0 else 1.0
                for k in range(9):
                    fout[k, j, i] = feq_k(k, rho, 0.0, ub)
                rho_a[j, i] = rho
                ux_a[j, i] = 0.0
                uy_a[j, i] = ub
                imp -= rho * ub
    return imp


@njit(cache=True)
def shift_up(a3, fill):
    """Shift a (n, ny, nx) array up by one row (content moves to larger j); row 0 gets `fill[k]`."""
    n, ny, nx = a3.shape
    for k in range(n):
        for j in range(ny - 1, 0, -1):
            for i in range(nx):
                a3[k, j, i] = a3[k, j - 1, i]
        for i in range(nx):
            a3[k, 0, i] = fill[k]
