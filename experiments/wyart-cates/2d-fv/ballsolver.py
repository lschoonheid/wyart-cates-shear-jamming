"""Finite-volume solver: a ball settling in a Wyart-Cates (WC) suspension, axisymmetric (or planar) 2D.

This file is a module. The scripts in this folder import it; it does not run by itself.

Frame:    the frame of the ball. The ball is at rest at (r, z) = (0, 0). It falls in the lab with the speed U(t) > 0 downwards.
          Thus the suspension enters at the bottom with the upward velocity U, the container wall moves upwards with U,
          and the fluid feels the fictitious force rho dU/dt (upwards).
Geometry: "axi":    a sphere of radius R on the axis of a cylinder of radius Rc (coordinates r, z).
          (Params.shape: also a flat-ended cylinder, a long rod with a flat tip, or a rod with a hemispherical tip.)
          "planar": a cylinder of radius R in a channel of half-width Rc (coordinates x, z), with a symmetry plane at x = 0.
Units:    SI.
Equations (suspension of uniform density rho, incompressible):
    momentum    rho (du/dt + u . grad u) = -grad P + div(2 eta(f) D) + rho dU/dt e_z      (P: pressure without hydrostatics)
    mass        div u = 0
    viscosity   eta(f) = eta_s (1 - phi / phi_J(f))^-2,  phi_J(f) = phi_m f + phi_0 (1 - f)      Richards et al. 2019, eqs. 2-3
    friction    df/dt + u . grad f = -(gdot / gamma0 + 1 / t_r) (f - f_hat(sigma))                Richards et al. 2019, eq. 11
                f_hat(sigma) = exp(-(sigma* / sigma)^beta),  sigma = eta(f) gdot,  gdot = sqrt(2 D:D)
    ball        mu dU/dt = mu g - F,   mu = m_ball - rho V_ball (buoyancy-corrected mass), F = upward force of the fluid
Numerics:
    - staggered (MAC) grid with square cells h; u on the r-faces, w on the z-faces, P and f in the cells
    - viscous term from the dissipation: K = sum B^T diag(2 eta V) B, thus symmetric for any viscosity contrast
    - one sparse direct solve per step for velocity and pressure, viscosity of the last step (implicit), convection explicit (upwind)
    - the ball: penalization (a very large drag inside the ball); F = the sum of this drag
    - the ball equation is coupled implicitly: the system is linear in the new U, so two right-hand sides give the solution for any U
    - f: upwind advection, then the exact exponential relaxation towards f_hat
      (optional nonlocal length ell: f_hat of the stress smoothed over ell, (1 - ell^2 lap) sigma_s = sigma in the fluid,
       zero flux at the ball and walls; this gives the frictional regions a finite width ~ell instead of the grid size)
    - boundaries: inflow at the bottom (w = U, u = 0, f = 0), wall at r = Rc (w = U, u = 0), outflow at the top (no stress)
    - optional container bottom (Params.bottom > 0): a solid floor at z_b(t), initially -bottom, that moves up with U in the
      ball frame (dz_b/dt = U). Penalization towards (u, w) = (0, U) with a sub-cell volume fraction chi, so the floor moves
      smoothly through the grid; f is carried along in the floor (no reset); the nonlocal smoothing has zero flux at the floor.
      Below the floor the inflow is the floor itself, so the upward flux U A is carried by the floor (closed container).
"""
from dataclasses import dataclass, field

import numpy as np
import scipy.sparse as sp
from scipy.sparse.linalg import splu


# ---------------------------------------------------------------- parameters
@dataclass
class Params:
    # suspension: Richards et al. 2019 (cornstarch fit), eta_s of water as in von Kann et al. 2013
    rho: float = 1600.0          # suspension density
    eta_s: float = 1e-3          # solvent viscosity
    phi: float = 0.455           # packing fraction
    phi_m: float = 0.457         # jamming fraction with friction
    phi_0: float = 0.546         # jamming fraction without friction
    sigma_star: float = 5.1      # onset stress
    beta: float = 0.94           # exponent of f_hat
    gamma0: float = 0.1          # strain scale of contact formation
    t_r: float = 0.24            # time scale of contact relaxation
    eta_max_ratio: float = 1e5   # cap of eta / eta_s (the model diverges at jamming)
    newtonian_eta: float = 0.0   # > 0: constant viscosity, no WC model (for validation)
    # ball and container
    geometry: str = "axi"        # "axi" or "planar"
    R: float = 0.02              # ball radius (other shapes: body radius)
    shape: str = "sphere"        # "sphere"; "cylinder": flat-ended cylinder of length L centred at 0;
                                 # "rod": flat tip at z = 0, extends through the top of the domain;
                                 # "capped_rod": rod with a hemispherical tip (centre of the hemisphere at z = 0)
    L: float = 0.04              # length of the "cylinder" shape
    Rc: float = 0.06             # container radius (planar: half-width)
    mu: float = 0.02             # buoyancy-corrected mass (planar: per unit length)
    g: float = 9.81
    # grid
    h: float = 1.25e-3           # cell size
    z_below: float = 0.08        # domain from -z_below (inflow) ...
    z_above: float = 0.12        # ... to +z_above (outflow)
    # time
    cfl: float = 0.4
    dt_max: float = 5e-4
    pen: float = 1e6             # penalization: drag coefficient inside the ball, in units of rho V / dt
    node_mean: str = "arithmetic"  # viscosity on the nodes (for the shear strain): "arithmetic" or "harmonic" mean of the cells
    ell: float = 0.0             # nonlocal length (0: local WC model), see ell_mode
    ell_mode: str = "stress"     # "stress": f_hat of the stress smoothed over ell in the fluid (zero flux at the ball);
                                 # "fhat": old variant, f_hat smoothed over all cells including the ball (removes thickening; not used)
    bottom: float = 0.0          # > 0: solid container bottom this far below the ball centre at t = 0 (needs z_below >= bottom)
    mask_shift: float = 0.5      # unknowns closer than R + mask_shift h to the centre are inside (calibrated: validate_stokes_drag.py)


@dataclass
class State:
    t: float = 0.0
    U: float = 0.0               # downward speed of the ball in the lab
    x: np.ndarray = field(default=None)   # velocity unknowns (see Solver)
    f: np.ndarray = field(default=None)   # fraction of frictional contacts in the cells (Nr, Nz)
    zb: float = None             # height of the container bottom in the ball frame (None: no bottom)


# ---------------------------------------------------------------- solver
class Solver:
    """Vector x of velocity unknowns: [u (Nr+1, Nz), w (Nr, Nz+1), w at the wall (Nz+1), u at the bottom (Nr+1)]."""

    def __init__(self, p: Params):
        self.p = p
        h = p.h
        self.Nr = Nr = int(round(p.Rc / h))
        self.Nz = Nz = int(round((p.z_below + p.z_above) / h))
        self.rf = np.arange(Nr + 1) * h                  # r of the faces
        self.rc = (np.arange(Nr) + 0.5) * h              # r of the cell centres
        self.zf = -p.z_below + np.arange(Nz + 1) * h
        self.zc = self.zf[:-1] + 0.5 * h
        axi = p.geometry == "axi"
        self.axi = axi

        nu, nw, nww, nub = (Nr + 1) * Nz, Nr * (Nz + 1), Nz + 1, Nr + 1
        self.n = nu + nw + nww + nub
        self.iu = lambda i, j: i * Nz + j
        self.iw = lambda i, j: nu + i * (Nz + 1) + j
        self.iww = lambda j: nu + nw + j
        self.iub = lambda i: nu + nw + nww + i
        self.nu, self.nw = nu, nw

        two_pi = 2 * np.pi if axi else 1.0
        Ic, Jc = np.meshgrid(np.arange(Nr), np.arange(Nz), indexing="ij")     # cells
        Ic, Jc = Ic.ravel(), Jc.ravel()
        cell = Ic * Nz + Jc
        nc = Nr * Nz
        rc_c = self.rc[Ic]
        self.Vc = two_pi * (rc_c if axi else 1.0) * h * h

        def mat(rows, cols, vals, nrows):
            return sp.csr_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))), shape=(nrows, self.n))

        # strain components in the cells
        self.Err = mat([cell, cell], [self.iu(Ic + 1, Jc), self.iu(Ic, Jc)], [np.full(nc, 1 / h), np.full(nc, -1 / h)], nc)
        self.Ezz = mat([cell, cell], [self.iw(Ic, Jc + 1), self.iw(Ic, Jc)], [np.full(nc, 1 / h), np.full(nc, -1 / h)], nc)
        if axi:
            self.Ett = mat([cell, cell], [self.iu(Ic, Jc), self.iu(Ic + 1, Jc)], [0.5 / rc_c, 0.5 / rc_c], nc)
        else:
            self.Ett = sp.csr_matrix((nc, self.n))
        # divergence, integrated over the cell
        if axi:
            self.Dv = mat([cell, cell, cell, cell],
                          [self.iu(Ic + 1, Jc), self.iu(Ic, Jc), self.iw(Ic, Jc + 1), self.iw(Ic, Jc)],
                          [two_pi * h * self.rf[Ic + 1], -two_pi * h * self.rf[Ic], two_pi * h * rc_c, -two_pi * h * rc_c], nc)
        else:
            self.Dv = mat([cell] * 4, [self.iu(Ic + 1, Jc), self.iu(Ic, Jc), self.iw(Ic, Jc + 1), self.iw(Ic, Jc)],
                          [np.full(nc, h), np.full(nc, -h), np.full(nc, h), np.full(nc, -h)], nc)

        # shear strain E_rz on the nodes i = 1..Nr, j = 0..Nz-1 (axis: zero by symmetry; top: no-stress outflow)
        In, Jn = np.meshgrid(np.arange(1, Nr + 1), np.arange(Nz), indexing="ij")
        In, Jn = In.ravel(), Jn.ravel()
        nn = In.size
        node = np.arange(nn)
        rows, cols, vals = [], [], []
        # du/dz
        a = Jn >= 1
        rows += [node[a], node[a]]; cols += [self.iu(In[a], Jn[a]), self.iu(In[a], Jn[a] - 1)]; vals += [np.full(a.sum(), 0.5 / h), np.full(a.sum(), -0.5 / h)]
        b = ~a
        rows += [node[b], node[b]]; cols += [self.iu(In[b], 0), self.iub(In[b])]; vals += [np.full(b.sum(), 1.0 / h), np.full(b.sum(), -1.0 / h)]
        # dw/dr
        a = In <= Nr - 1
        rows += [node[a], node[a]]; cols += [self.iw(In[a], Jn[a]), self.iw(In[a] - 1, Jn[a])]; vals += [np.full(a.sum(), 0.5 / h), np.full(a.sum(), -0.5 / h)]
        b = ~a
        rows += [node[b], node[b]]; cols += [self.iww(Jn[b]), self.iw(Nr - 1, Jn[b])]; vals += [np.full(b.sum(), 1.0 / h), np.full(b.sum(), -1.0 / h)]
        self.Erz = mat(rows, cols, vals, nn)
        wr = np.where(In == Nr, 0.5, 1.0) * np.where(Jn == 0, 0.5, 1.0)
        self.Vn = two_pi * (self.rf[In] if axi else 1.0) * h * h * wr
        # viscosity on the nodes: mean of the existing neighbour cells
        rows, cols = [], []
        for di in (-1, 0):
            for dj in (-1, 0):
                ci, cj = In + di, Jn + dj
                ok = (ci >= 0) & (ci < Nr) & (cj >= 0) & (cj < Nz)
                rows.append(node[ok]); cols.append(ci[ok] * Nz + cj[ok])
        rows, cols = np.concatenate(rows), np.concatenate(cols)
        A = sp.csr_matrix((np.ones(rows.size), (rows, cols)), shape=(nn, nc))
        self.node_avg = sp.diags(1 / np.asarray(A.sum(axis=1)).ravel()) @ A

        # mass (rho times the volume of each unknown), positions, free and fixed unknowns
        M = np.zeros(self.n)
        Iu, Ju = np.meshgrid(np.arange(Nr + 1), np.arange(Nz), indexing="ij")
        Iw, Jw = np.meshgrid(np.arange(Nr), np.arange(Nz + 1), indexing="ij")
        M[self.iu(Iu, Ju)] = p.rho * two_pi * (self.rf[Iu] if axi else 1.0) * h * h
        M[self.iw(Iw, Jw)] = p.rho * two_pi * (self.rc[Iw] if axi else 1.0) * h * h * np.where(Jw == Nz, 0.5, 1.0)
        self.M = M
        free = np.zeros(self.n, bool)
        free[self.iu(Iu, Ju)] = (Iu >= 1) & (Iu <= Nr - 1)
        free[self.iw(Iw, Jw)] = Jw >= 1
        self.free = np.where(free)[0]
        self.fixed = np.where(~free)[0]
        d = np.zeros(self.n)                              # fixed values per unit U
        d[self.iw(np.arange(Nr), 0)] = 1.0
        d[self.iww(np.arange(Nz + 1))] = 1.0
        self.dU = d
        self.is_w = np.zeros(self.n, bool)
        self.is_w[self.iw(Iw, Jw)] = True
        zpos = np.full(self.n, np.inf)                    # z of each velocity unknown (inf: never inside the floor)
        zpos[self.iu(Iu, Ju)] = self.zc[Ju]
        zpos[self.iw(Iw, Jw)] = self.zf[Jw]
        self.zpos = zpos
        self._smooth_key = None
        # inside the ball
        inside = np.zeros(self.n, bool)
        R_mask = p.R + p.mask_shift * h
        inside[self.iu(Iu, Ju)] = self.in_body(self.rf[Iu], self.zc[Ju], p.mask_shift * h)
        inside[self.iw(Iw, Jw)] = self.in_body(self.rc[Iw], self.zf[Jw], p.mask_shift * h)
        self.inside = inside
        rr, zz = self.rc[:, None], self.zc[None, :]
        self.in_ball_cells = self.in_body(rr, zz, 0.0)
        self.fluid_cells = ~self.in_body(rr, zz, p.mask_shift * h)
        mask = self.fluid_cells.ravel() if p.ell_mode == "stress" else None
        self.smooth = splu(self.helmholtz(p.ell, mask).tocsc()) if p.ell > 0 else None

    def in_body(self, r, z, grow):
        """True where (r, z) lies inside the body grown by `grow` (the mask shift)."""
        p = self.p
        Rg = p.R + grow
        if p.shape == "sphere":
            return r ** 2 + z ** 2 < Rg ** 2
        if p.shape == "cylinder":
            return (r < Rg) & (np.abs(z) < 0.5 * p.L + grow)
        if p.shape == "rod":
            return (r < Rg) & (z > -grow)
        if p.shape == "capped_rod":
            return ((r < Rg) & (z > 0)) | (r ** 2 + z ** 2 < Rg ** 2)
        raise ValueError(p.shape)

    def helmholtz(self, ell, mask=None):
        """Matrix of (1 - ell^2 lap) on the cells, zero normal gradient on all boundaries (axisymmetric or planar Laplacian).
        mask: couple only cells that are both True (zero flux into the other cells, which keep their value)."""
        Nr, Nz, h = self.Nr, self.Nz, self.p.h
        I, J = np.meshgrid(np.arange(Nr), np.arange(Nz), indexing="ij")
        I, J = I.ravel(), J.ravel()
        c = I * Nz + J
        rows, cols, vals = [c], [c], [np.ones(c.size)]
        diag = np.zeros(c.size)
        rc = self.rc[I]
        for di, dj, wgt in [(1, 0, (rc + 0.5 * h) / rc if self.axi else 1.0), (-1, 0, (rc - 0.5 * h) / rc if self.axi else 1.0),
                            (0, 1, 1.0), (0, -1, 1.0)]:
            ok = (I + di >= 0) & (I + di < Nr) & (J + dj >= 0) & (J + dj < Nz)
            if mask is not None:
                nb = np.clip((I + di) * Nz + J + dj, 0, Nr * Nz - 1)
                ok &= mask[c] & mask[nb]
            wv = (np.broadcast_to(wgt, c.shape) * ell ** 2 / h ** 2)[ok]
            rows.append(c[ok]); cols.append(((I + di) * Nz + J + dj)[ok]); vals.append(-wv)
            np.add.at(diag, c[ok], wv)
        rows.append(c); cols.append(c); vals.append(diag)
        return sp.csr_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))), shape=(Nr * Nz, Nr * Nz))

    # ------------------------------------------------------------ model
    def viscosity(self, f):
        p = self.p
        if p.newtonian_eta > 0:
            return np.full_like(f, p.newtonian_eta)
        phi_j = p.phi_m * f + p.phi_0 * (1 - f)
        x = np.minimum(p.phi / phi_j, 1 - p.eta_max_ratio ** -0.5)
        return p.eta_s * (1 - x) ** -2

    def f_hat(self, sigma):
        p = self.p
        return np.exp(-(p.sigma_star / np.maximum(sigma, 1e-12)) ** p.beta)

    # ------------------------------------------------------------ fields
    def split(self, x):
        Nr, Nz = self.Nr, self.Nz
        u = x[:self.nu].reshape(Nr + 1, Nz)
        w = x[self.nu:self.nu + self.nw].reshape(Nr, Nz + 1)
        w_wall = x[self.iww(np.arange(Nz + 1))]
        return u, w, w_wall

    def strain_rate(self, x):
        """gdot = sqrt(2 D:D) in the cells."""
        h, Nr, Nz = self.p.h, self.Nr, self.Nz
        u, w, w_wall = self.split(x)
        err = np.diff(u, axis=0) / h
        ezz = np.diff(w, axis=1) / h
        ett = 0.5 * (u[1:] + u[:-1]) / self.rc[:, None] if self.axi else 0.0
        # E_rz on all nodes (Nr+1, Nz+1)
        dudz = np.zeros((Nr + 1, Nz + 1))
        dudz[:, 1:-1] = np.diff(u, axis=1) / h
        dudz[:, 0] = u[:, 0] / (0.5 * h)                 # u = 0 at the inflow
        dwdr = np.zeros((Nr + 1, Nz + 1))
        dwdr[1:-1] = np.diff(w, axis=0) / h
        dwdr[-1] = (w_wall - w[-1]) / (0.5 * h)
        erz = 0.5 * (dudz + dwdr)
        erz_c = 0.25 * (erz[:-1, :-1] + erz[1:, :-1] + erz[:-1, 1:] + erz[1:, 1:])
        return np.sqrt(2 * (err ** 2 + ett ** 2 + ezz ** 2 + 2 * erz_c ** 2))

    def convection(self, x, U):
        """(u . grad) u on all unknowns (first-order upwind), zero on the fixed ones."""
        h, Nr, Nz = self.p.h, self.Nr, self.Nz
        u, w, w_wall = self.split(x)
        out = np.zeros(self.n)
        # w-faces (i, j), j = 1..Nz
        ub = np.zeros((Nr, Nz + 1))                      # u averaged to the w-faces
        uc = 0.5 * (u[1:] + u[:-1])                       # (Nr, Nz) at the cell centres
        ub[:, 1:-1] = 0.5 * (uc[:, 1:] + uc[:, :-1])
        ub[:, -1] = uc[:, -1]
        wp = np.concatenate([w[:1], w, w_wall[None, :]], axis=0)   # symmetry at the axis, wall value outside
        dwdr_m = (wp[1:-1] - wp[:-2]) / h
        dwdr_p = (wp[2:] - wp[1:-1]) / h
        dwdr_p[-1] *= 2.0                                 # the wall is at h/2
        dwdr = np.where(ub > 0, dwdr_m, dwdr_p)
        wz = np.concatenate([w, w[:, -1:]], axis=1)       # zero gradient at the outflow
        dwdz_m = np.zeros_like(w); dwdz_m[:, 1:] = np.diff(w, axis=1) / h
        dwdz_p = (wz[:, 1:] - wz[:, :-1]) / h
        dwdz = np.where(w > 0, dwdz_m, dwdz_p)
        cw = w * dwdz + ub * dwdr
        # u-faces (i, j), i = 1..Nr-1
        wb = 0.5 * (w[:, 1:] + w[:, :-1])                 # (Nr, Nz) at the cell centres
        wbu = np.zeros((Nr + 1, Nz))
        wbu[1:-1] = 0.5 * (wb[1:] + wb[:-1])
        dudr_m = np.zeros_like(u); dudr_m[1:] = np.diff(u, axis=0) / h
        dudr_p = np.zeros_like(u); dudr_p[:-1] = np.diff(u, axis=0) / h
        dudr = np.where(u > 0, dudr_m, dudr_p)
        up = np.concatenate([-u[:, :1], u, u[:, -1:]], axis=1)    # u = 0 at the inflow (mirror), zero gradient at the outflow
        dudz_m = (up[:, 1:-1] - up[:, :-2]) / h
        dudz_m[:, 0] *= 0.5 * 2.0                          # mirror point at h: (u0 - (-u0)) / h = 2 u0 / h, i.e. u0 / (h/2)
        dudz_p = (up[:, 2:] - up[:, 1:-1]) / h
        dudz = np.where(wbu > 0, dudz_m, dudz_p)
        cu = u * dudr + wbu * dudz
        out[:self.nu] = cu.ravel()
        out[self.nu:self.nu + self.nw] = cw.ravel()
        out[self.fixed] = 0.0
        return out

    def advect_f(self, f, x, dt):
        """Upwind advection of f in the cells; f = 0 enters at the bottom."""
        h = self.p.h
        u, w, _ = self.split(x)
        uc = 0.5 * (u[1:] + u[:-1])
        wc = 0.5 * (w[:, 1:] + w[:, :-1])
        fr = np.concatenate([f[:1], f, f[-1:]], axis=0)
        fz = np.concatenate([np.zeros((f.shape[0], 1)), f, f[:, -1:]], axis=1)
        dfdr = np.where(uc > 0, (fr[1:-1] - fr[:-2]) / h, (fr[2:] - fr[1:-1]) / h)
        dfdz = np.where(wc > 0, (fz[:, 1:-1] - fz[:, :-2]) / h, (fz[:, 2:] - fz[:, 1:-1]) / h)
        return f - dt * (uc * dfdr + wc * dfdz)

    # ------------------------------------------------------------ time step
    def initial_state(self, U0=0.0):
        x = np.zeros(self.n)
        x[self.is_w] = U0                                  # uniform flow past the ball (not divergence-free near it; fixed by the first step)
        x[self.fixed] = U0 * self.dU[self.fixed]
        x[self.inside] = 0.0
        zb = -self.p.bottom if self.p.bottom > 0 else None
        return State(t=0.0, U=U0, x=x, f=np.zeros((self.Nr, self.Nz)), zb=zb)

    def floor_fraction(self, zb):
        """Volume fraction chi in [0, 1] of the floor (z < zb) around each velocity unknown."""
        return np.clip((zb - self.zpos) / self.p.h + 0.5, 0.0, 1.0)

    def smoother(self, zb):
        """LU of the nonlocal smoothing matrix; with a floor, refactorised when the floor crosses a cell centre."""
        if zb is None:
            return self.smooth
        k = int(np.floor((zb - self.zc[0]) / self.p.h))
        if k != self._smooth_key:
            mask = self.fluid_cells & (self.zc[None, :] >= zb)
            self._smooth = splu(self.helmholtz(self.p.ell, mask.ravel()).tocsc())
            self._smooth_key = k
        return self._smooth

    def step(self, s: State, forced_U=None):
        """One time step. forced_U: keep the ball at this speed (no ball equation, no fictitious force)."""
        p = self.p
        vmax = max(np.abs(s.x).max(), abs(s.U), 1e-6)
        dt = min(p.dt_max, p.cfl * p.h / vmax)
        eta = self.viscosity(s.f)
        eta_c = eta.ravel()
        eta_n = self.node_avg @ eta_c if p.node_mean == "arithmetic" else 1.0 / (self.node_avg @ (1.0 / eta_c))
        K = (self.Err.T @ sp.diags(2 * eta_c * self.Vc) @ self.Err
             + self.Ezz.T @ sp.diags(2 * eta_c * self.Vc) @ self.Ezz
             + self.Erz.T @ sp.diags(4 * eta_n * self.Vn) @ self.Erz)
        if self.axi:
            K = K + self.Ett.T @ sp.diags(2 * eta_c * self.Vc) @ self.Ett
        pen = np.where(self.inside, p.pen * self.M / dt, 0.0)
        pen_floor = p.pen * self.M / dt * self.floor_fraction(s.zb) if s.zb is not None else np.zeros(self.n)
        A = (K + sp.diags(self.M / dt + pen + pen_floor)).tocsc()
        fr, fx = self.free, self.fixed
        A_ff = A[fr][:, fr]
        A_fD = A[fr][:, fx]
        Dv = self.Dv.tocsc()
        Dv_f, Dv_D = Dv[:, fr], Dv[:, fx]
        nc = Dv.shape[0]
        S = sp.bmat([[A_ff, -Dv_f.T], [-Dv_f, None]], format="csc")
        lu = splu(S)    # needs true row pivoting: the penalised ball makes S nearly singular. Tested 2026-12-16:
                        # MKL PARDISO (static pivoting) gave relative residuals ~1e-2 on this system, SuperLU ~2e-7.

        conv = self.convection(s.x, s.U)
        base = (self.M / dt * s.x - self.M * conv)[fr]
        d = self.dU[fx]
        rho_V_w = np.where(self.is_w, self.M, 0.0)[fr]
        if forced_U is None:
            r0 = np.concatenate([base - rho_V_w * s.U / dt, np.zeros(nc)])
            r1 = np.concatenate([rho_V_w / dt - A_fD @ d, Dv_D @ d])
        else:
            r0 = np.concatenate([base, np.zeros(nc)])
            r1 = np.concatenate([-A_fD @ d, Dv_D @ d])
        r1[:fr.size] += (pen_floor * self.is_w)[fr]          # floor: w -> U (per unit U), u -> 0
        y0, y1 = lu.solve(r0), lu.solve(r1)
        nf = fr.size
        pen_w = (pen * self.is_w)[fr]
        sym = 1.0 if self.axi else 2.0                     # planar: only the half x > 0 is simulated
        F0, F1 = sym * (pen_w @ y0[:nf]), sym * (pen_w @ y1[:nf])
        if forced_U is None:
            U = (p.mu * s.U / dt + p.mu * p.g - F0) / (p.mu / dt + F1)
        else:
            U = forced_U
        y = y0 + U * y1
        x = np.zeros(self.n)
        x[fr] = y[:nf]
        x[fx] = U * d
        F = F0 + U * F1

        # friction field: advect, then relax exactly at the new strain rate
        gdot = self.strain_rate(x)
        f = self.advect_f(s.f, x, dt)
        sigma = eta * gdot
        smooth = self.smoother(s.zb) if self.smooth is not None else None
        fluid = self.fluid_cells if s.zb is None else self.fluid_cells & (self.zc[None, :] >= s.zb)
        if smooth is not None and p.ell_mode == "stress":
            sig_s = np.where(fluid, sigma, 0.0)
            target = self.f_hat(smooth.solve(sig_s.ravel()).reshape(sigma.shape))
        else:
            target = self.f_hat(sigma)
            if self.smooth is not None:
                target = np.clip(self.smooth.solve(target.ravel()).reshape(target.shape), 0.0, 1.0)
        rate = gdot / p.gamma0 + 1 / p.t_r
        f = target + (f - target) * np.exp(-rate * dt)
        f = np.clip(f, 0.0, 1.0)
        f[self.in_ball_cells] = 0.0
        zb = None
        if s.zb is not None:                               # f is not reset in the floor: zeroing a row each time the floor passes
            zb = s.zb + U * dt                                 # a cell centre removed a row of the jammed layer (grid-periodic spikes)
        out = State(t=s.t + dt, U=U, x=x, f=f, zb=zb)
        diag = {"dt": dt, "F": F, "P": y[nf:], "gdot": gdot, "sigma": sigma, "eta": eta}
        return out, diag
