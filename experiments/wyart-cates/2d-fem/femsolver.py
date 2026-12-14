"""Finite-element solver: a ball settling in a Wyart-Cates (WC) suspension, axisymmetric. Cross-check of ../2d-fv/ballsolver.py.

This file is a module. The scripts in this folder import it; it does not run by itself.

Frame:    the frame of the ball, exactly as in ../2d-fv/ballsolver.py. The ball (radius R) is at rest at (r, z) = (0, 0) on the
          axis of a cylinder of radius Rc. It falls in the lab with the speed U(t) > 0 downwards. Thus the suspension enters at
          the bottom with the upward velocity U, the container wall moves upwards with U, and the fluid feels the fictitious
          force rho dU/dt e_z.
Units:    SI.
Equations (suspension of uniform density rho, incompressible):
    momentum    rho (du/dt + u . grad u) = -grad P + div(2 eta(f) D) + rho dU/dt e_z
    mass        div u = 0
    viscosity   eta(f) = eta_s (1 - phi / phi_J(f))^-2,  phi_J(f) = phi_m f + phi_0 (1 - f),  phi / phi_J capped (eta <= 1e5 eta_s)
    friction    df/dt + u . grad f = -(gdot / gamma0 + 1 / t_r) (f - f_hat(sigma))
                f_hat(sigma) = exp(-(sigma* / sigma)^beta),  sigma = eta(f) gdot,  gdot = sqrt(2 D:D)  (D includes u_r / r)
    ball        (mu + rho V) dU/dt = mu g - F,  mu = buoyancy-corrected mass, mu + rho V = the full mass of the ball,
                F = upward force of the fluid on the ball surface (pressure without hydrostatics + viscous), computed in the ball frame.
                Why mu + rho V: in the ball frame the fluid obeys rho Du'/Dt = ... + rho dU/dt e_z with u' = u_lab + U e_z, so
                Du'/Dt = Du_lab/Dt + dU/dt e_z and the fictitious force cancels; the ball-frame pressure equals the lab pressure
                and F equals the lab force. The lab equation of the ball is m dU/dt = mu g - F with the full mass m.
                (The FV code writes mu dU/dt = mu g - F_pen; its F_pen holds the fluid inside the ball at rest against the
                fictitious force as well, F_pen = F + rho V dU/dt, so both codes solve the same equation.)
Boundaries: ball surface no slip (u = 0); axis u_r = 0; inflow z = z_bottom: u_r = 0, w = U, f = 0; wall r = Rc: u_r = 0, w = U;
          outflow z = z_top: do nothing (sigma . n = 0) plus a backflow stabilisation (inflowing parts get rho |u.n| u . v).
Numerics:
    - body-fitted triangle mesh from gmsh (straight edges; the ball is a polygon), refined near the ball and in its wake
    - Taylor-Hood P2-P1 elements, axisymmetric weak form (weights r dr dz, hoop term 2 eta u_r v_r / r^2)
    - backward Euler; viscosity from f of the last step; convection linearised (Oseen, advecting velocity u^n)
    - SUPG stabilisation of the convection (test function tau (u^n . grad) v on the residual without the viscous term;
      tau = [(2|u^n|/h)^2 + 9 (4 nu / h^2)^2]^-1/2 with h = half the element size for P2)
    - one sparse LU (SuperLU) per step; the system is linear in the new U (Dirichlet values and the body force rho (U - U^n)/dt),
      so two right-hand sides give y = y0 + U y1, and F = F0 + U F1 (implicit coupling with the ball, as in the FV code)
    - F: the consistent reaction force, i.e. the residual of the discrete momentum equation on the w-unknowns of the ball surface
    - f on the P2 nodes: semi-Lagrangian advection (f^n interpolated at the departure point x - u^{n+1} dt; f = 0 below the
      inflow), then the exact exponential relaxation towards f_hat(eta(f) gdot), gdot averaged to the nodes, f clipped to [0, 1]
    - optional nonlocal length ell, P2, fluid only, zero normal gradient on all boundaries (ball, walls):
      ell_mode "stress" (default, as ../2d-fv): f_hat(sigma_s) with (1 - ell^2 lap) sigma_s = sigma;
      ell_mode "fhat" (the old variant; the run ell5_phi0.460_mu0.02 used it): f relaxes towards f_tilde, (1 - ell^2 lap) f_tilde = f_hat
"""
from dataclasses import dataclass, field

import numpy as np
import scipy.sparse as sp
from scipy.sparse.linalg import LinearOperator, gmres, splu
from scipy.spatial import cKDTree
from skfem import (Basis, BilinearForm, ElementTriP1, ElementTriP2, ElementVector, FacetBasis, LinearForm, MeshTri,
                   asm)
from skfem.quadrature import get_quadrature


# ---------------------------------------------------------------- parameters
@dataclass
class Params:
    # suspension: Richards et al. 2019 (cornstarch fit), as ../2d-fv/ballsolver.py
    rho: float = 1600.0
    eta_s: float = 1e-3
    phi: float = 0.455
    phi_m: float = 0.457
    phi_0: float = 0.546
    sigma_star: float = 5.1
    beta: float = 0.94
    gamma0: float = 0.1
    t_r: float = 0.24
    eta_max_ratio: float = 1e5
    ell: float = 0.0             # nonlocal length (0: local WC model)
    ell_mode: str = "stress"     # "stress": f_hat(sigma_s), (1 - ell^2 lap) sigma_s = sigma; "fhat": smooth f_hat itself
    newtonian_eta: float = 0.0   # > 0: constant viscosity, no WC model (validation)
    # ball and container
    R: float = 0.02
    Rc: float = 0.06
    mu: float = 0.02
    g: float = 9.81
    z_below: float = 0.08
    z_above: float = 0.12
    # mesh (element sizes, gmsh)
    h_ball: float = 0.6e-3       # on the ball surface
    h_near: float = 1.2e-3       # in the box around the ball and its wake: r < 1.75 R, -1.75 R < z < 4 R
    h_far: float = 3.0e-3        # elsewhere
    # time
    cfl: float = 0.4
    dt_max: float = 5e-4
    supg: bool = True
    backflow: float = 1.0        # factor of the backflow stabilisation at the outflow
    lu_reuse: int = 0            # > 0: reuse the LU for up to this many steps as a GMRES preconditioner
    gmres_rtol: float = 1e-10
    gmres_maxit: int = 12


@dataclass
class State:
    t: float = 0.0
    U: float = 0.0
    y: np.ndarray = field(default=None)   # [velocity (vector P2, interleaved u_r, w), pressure (P1)]
    f: np.ndarray = field(default=None)   # f on the scalar P2 nodes


# ---------------------------------------------------------------- mesh
def make_mesh(p: Params) -> MeshTri:
    import gmsh
    gmsh.initialize()
    gmsh.option.setNumber("General.Terminal", 0)
    gmsh.model.add("ball")
    occ = gmsh.model.occ
    rect = occ.addRectangle(0, -p.z_below, 0, p.Rc, p.z_below + p.z_above)
    disk = occ.addDisk(0, 0, 0, p.R, p.R)
    occ.cut([(2, rect)], [(2, disk)])
    occ.synchronize()
    ball = []
    for dim, tag in gmsh.model.getEntities(1):
        x0, y0, _, x1, y1, _ = gmsh.model.getBoundingBox(dim, tag)
        if x1 < p.R * 1.01 and y0 > -p.R * 1.01 and y1 < p.R * 1.01 and x1 - x0 > 0.5 * p.R:
            ball.append(tag)
    fd = gmsh.model.mesh.field
    fd.add("Distance", 1)
    fd.setNumbers(1, "CurvesList", ball)
    fd.setNumber(1, "Sampling", 400)
    fd.add("Threshold", 2)
    fd.setNumber(2, "InField", 1)
    fd.setNumber(2, "SizeMin", p.h_ball)
    fd.setNumber(2, "SizeMax", p.h_far)
    fd.setNumber(2, "DistMin", 0.0)
    fd.setNumber(2, "DistMax", 2.5 * p.R)
    fd.add("Box", 3)
    fd.setNumber(3, "VIn", p.h_near)
    fd.setNumber(3, "VOut", p.h_far)
    fd.setNumber(3, "XMin", 0)
    fd.setNumber(3, "XMax", 1.75 * p.R)
    fd.setNumber(3, "YMin", -1.75 * p.R)
    fd.setNumber(3, "YMax", 4 * p.R)
    fd.setNumber(3, "Thickness", 1.5 * p.R)
    fd.add("Min", 4)
    fd.setNumbers(4, "FieldsList", [2, 3])
    fd.setAsBackgroundMesh(4)
    gmsh.option.setNumber("Mesh.MeshSizeExtendFromBoundary", 0)
    gmsh.option.setNumber("Mesh.MeshSizeFromPoints", 0)
    gmsh.option.setNumber("Mesh.MeshSizeFromCurvature", 0)
    gmsh.option.setNumber("Mesh.Algorithm", 6)
    gmsh.model.mesh.generate(2)
    tags, xyz, _ = gmsh.model.mesh.getNodes()
    et, _, enodes = gmsh.model.mesh.getElements(2)
    gmsh.finalize()
    tri = enodes[list(et).index(2)].reshape(-1, 3)
    idx = np.zeros(int(tags.max()) + 1, dtype=np.int64)
    idx[tags.astype(np.int64)] = np.arange(tags.size)
    pts = xyz.reshape(-1, 3)[:, :2].T.copy()
    t = idx[tri.astype(np.int64)].T
    used = np.unique(t)                                   # drop unused nodes (geometry points)
    remap = -np.ones(pts.shape[1], dtype=np.int64)
    remap[used] = np.arange(used.size)
    return MeshTri(np.ascontiguousarray(pts[:, used]), np.ascontiguousarray(remap[t]))


# ---------------------------------------------------------------- forms (x[0] = r, x[1] = z; u.grad[i][j] = d u_i / d x_j)
def _conv(b, ug):
    """(b . grad) u as a 2-vector."""
    return [b[0] * ug[0][0] + b[1] * ug[0][1], b[0] * ug[1][0] + b[1] * ug[1][1]]


@BilinearForm
def momentum(u, v, w):
    r = w.x[0]
    ug, vg = u.grad, v.grad
    visc = 2 * w.eta * (ug[0][0] * vg[0][0] + ug[1][1] * vg[1][1]
                        + 0.5 * (ug[0][1] + ug[1][0]) * (vg[0][1] + vg[1][0]) + u.value[0] * v.value[0] / r ** 2)
    cu = _conv(w.b, ug)
    lhs = w.rdt * (u.value[0] * v.value[0] + u.value[1] * v.value[1]) + w.rho * (cu[0] * v.value[0] + cu[1] * v.value[1])
    # SUPG: tau (b . grad v) . (rho u / dt + rho b . grad u)
    cv = _conv(w.b, vg)
    supg = w.tau * (cv[0] * (w.rdt * u.value[0] + w.rho * cu[0]) + cv[1] * (w.rdt * u.value[1] + w.rho * cu[1]))
    return (visc + lhs + supg) * r


@BilinearForm
def divergence(u, q, w):
    """q (1/r) d(r u_r)/dr + q dw/dz, times r. u: velocity (trial), q: pressure (test)."""
    r = w.x[0]
    return q * (u.grad[0][0] + u.value[0] / r + u.grad[1][1]) * r


@BilinearForm
def supg_pressure(p, v, w):
    """tau (b . grad v) . grad p, times r. p: pressure (trial), v: velocity (test)."""
    cv = _conv(w.b, v.grad)
    return w.tau * (cv[0] * p.grad[0] + cv[1] * p.grad[1]) * w.x[0]


@LinearForm
def rhs_old(v, w):
    """rho/dt u^n . (v + tau b . grad v), times r."""
    cv = _conv(w.b, v.grad)
    return w.rdt * (w.un[0] * (v.value[0] + w.tau * cv[0]) + w.un[1] * (v.value[1] + w.tau * cv[1])) * w.x[0]


@LinearForm
def rhs_ez(v, w):
    """rho/dt e_z . (v + tau b . grad v), times r: the body force per unit change of U."""
    cv = _conv(w.b, v.grad)
    return w.rdt * (v.value[1] + w.tau * cv[1]) * w.x[0]


@BilinearForm
def backflow(u, v, w):
    bn = w.b[0] * w.n[0] + w.b[1] * w.n[1]
    return w.beta * w.rho * np.maximum(-bn, 0.0) * (u.value[0] * v.value[0] + u.value[1] * v.value[1]) * w.x[0]


# ---------------------------------------------------------------- solver
class Solver:
    def __init__(self, p: Params, mesh: MeshTri = None):
        self.p = p
        m = self.mesh = mesh if mesh is not None else make_mesh(p)
        self.ev, self.es = ElementVector(ElementTriP2()), ElementTriP2()
        self.ub = Basis(m, self.ev, intorder=5)
        self.sb = self.ub.with_element(self.es)                  # scalar P2 (f), same quadrature
        self.pb = self.ub.with_element(ElementTriP1())
        self.nu, self.npr, self.ns = self.ub.N, self.pb.N, self.sb.N
        self.n = self.nu + self.npr
        self.xs = self.sb.doflocs                               # (2, ns) positions of the scalar P2 nodes
        # boundaries
        mid = m.p[:, m.facets].mean(axis=1)
        bf = m.boundary_facets()
        tol = 1e-9
        r_, z_ = mid[0, bf], mid[1, bf]
        dist = np.hypot(r_, z_)
        sel = {
            "axis": bf[r_ < tol],
            "bottom": bf[np.abs(z_ + p.z_below) < tol],
            "top": bf[np.abs(z_ - p.z_above) < tol],
            "wall": bf[np.abs(r_ - p.Rc) < tol],
            "ball": bf[(dist < 1.01 * p.R) & (r_ > tol)],
        }
        self.facets = sel
        dofs = {k: self.ub.get_dofs(v) for k, v in sel.items()}
        ur = lambda k: dofs[k].all(["u^1"])
        wz = lambda k: dofs[k].all(["u^2"])
        D = np.unique(np.concatenate([ur("axis"), ur("bottom"), ur("wall"), ur("ball"), wz("bottom"), wz("wall"), wz("ball")]))
        self.D = D
        self.I = np.setdiff1d(np.arange(self.n), D)
        g1 = np.zeros(self.n)
        g1[wz("bottom")] = 1.0
        g1[wz("wall")] = 1.0
        self.g1 = g1
        self.ball_w = wz("ball")
        # constant blocks
        self.B = asm(divergence, self.ub, self.pb)              # (npr, nu)
        # element size and the quadrature
        pt = m.p[:, m.t]
        area = 0.5 * np.abs((pt[0, 1] - pt[0, 0]) * (pt[1, 2] - pt[1, 0]) - (pt[0, 2] - pt[0, 0]) * (pt[1, 1] - pt[1, 0]))
        self.hK = np.sqrt(2 * area)                             # (nel,)
        self.rq = self.ub.global_coordinates().value[0]          # r at the quadrature points (nel, nqp)
        self.zq = self.ub.global_coordinates().value[1]
        self.dxr = self.ub.dx * self.rq                          # quadrature weights times r
        dq = np.hypot(self.rq, self.zq)
        self.shell_q = (dq > p.R) & (dq < 1.5 * p.R)
        # volume of the hole (the polygonal ball of revolution) and the full mass of the ball
        self.V_ball = np.pi * p.Rc ** 2 * (p.z_below + p.z_above) - 2 * np.pi * self.dxr.sum()
        self.m_ball = p.mu + p.rho * self.V_ball
        # top facets for the backflow term
        self.fb_top = FacetBasis(m, self.ev, facets=sel["top"], intorder=5)
        # strain rate on the nodes: a basis whose "quadrature points" are the 6 local P2 nodes
        X = np.array(self.es.doflocs).T
        self.ubn = Basis(m, self.ev, quadrature=(X, np.ones(X.shape[1]) / X.shape[1]))
        self.edofs = self.sb.element_dofs                       # (6, nel)
        self.node_count = np.bincount(self.edofs.ravel(), minlength=self.ns).astype(float)
        # point location (semi-Lagrangian): affine maps of the triangles
        self.tree = cKDTree(pt.mean(axis=1).T)
        p0 = pt[:, 0].T                                          # (nel, 2)
        J = np.stack([pt[:, 1].T - p0, pt[:, 2].T - p0], axis=2)  # (nel, 2, 2), columns = edge vectors
        self.Jinv = np.linalg.inv(J)
        self.p0 = p0
        self._setup_fast_assembly()
        if p.ell > 0:                                            # (M + ell^2 K) f_tilde = M f_hat, zero normal gradient everywhere
            Ms = asm(BilinearForm(lambda u, v, w: u * v * w.x[0]), self.sb)
            Ks = asm(BilinearForm(lambda u, v, w: (u.grad[0] * v.grad[0] + u.grad[1] * v.grad[1]) * w.x[0]), self.sb)
            self.Ms = Ms
            self.smooth = splu((Ms + p.ell ** 2 * Ks).tocsc())
        else:
            self.smooth = None
        self.stats = {"steps": 0, "factorizations": 0, "gmres_it": 0}

    # ------------------------------------------------------------ assembly (vectorised; the skfem forms above are the reference)
    def _setup_fast_assembly(self):
        """Basis functions at the quadrature points and a fixed sparsity pattern, with the unknowns ordered [free, Dirichlet]."""
        nel = self.mesh.t.shape[1]
        self.N = np.array([self.sb.basis[a][0].value for a in range(6)])      # (6, nel, nqp)
        self.G = np.array([self.sb.basis[a][0].grad for a in range(6)])       # (6, 2, nel, nqp)
        Np = np.array([self.pb.basis[k][0].value for k in range(3)])          # (3, nel, nqp)
        self.Gp = np.array([self.pb.basis[k][0].grad for k in range(3)])      # (3, 2, nel, nqp)
        W = self.dxr
        invr = 1.0 / self.rq
        gv = np.empty((nel, 12), dtype=np.int64)                              # local index 2a + c -> global velocity unknown
        gv[:, 0::2] = 2 * self.edofs.T
        gv[:, 1::2] = 2 * self.edofs.T + 1
        gp = self.nu + self.pb.element_dofs.T                                 # (nel, 3)
        # divergence of the local velocity basis functions, times r (the weight): (12, nel, nqp)
        Dv = np.empty((12,) + self.N.shape[1:])
        Dv[0::2] = self.G[:, 0] + self.N * invr
        Dv[1::2] = self.G[:, 1]
        self.Bloc = np.einsum("eq,keq,ieq->eki", W, Np, Dv)                  # (nel, 3, 12): int q div v r
        self.invr2W = invr ** 2 * W
        # new numbering: free unknowns first, then the Dirichlet ones
        n = self.n
        newidx = np.empty(n, dtype=np.int64)
        newidx[self.I] = np.arange(self.I.size)
        newidx[self.D] = self.I.size + np.arange(self.D.size)
        self.newidx = newidx
        rows = np.concatenate([np.repeat(gv, 12, axis=1).ravel(), np.repeat(gv, 3, axis=1).ravel(),
                               np.repeat(gp, 12, axis=1).ravel()])
        cols = np.concatenate([np.tile(gv, (1, 12)).ravel(), np.tile(gp, (1, 12)).ravel(), np.tile(gv, (1, 3)).ravel()])
        rows, cols = newidx[rows], newidx[cols]
        key, self.inv = np.unique(rows * n + cols, return_inverse=True)
        self.pat_rows, self.pat_cols = key // n, key % n
        self.indptr = np.concatenate([[0], np.cumsum(np.bincount(self.pat_rows, minlength=n))])
        self.gv = gv
        self.ballP = newidx[self.ball_w]

    def assemble(self, f, y, rdt):
        """System matrix (new numbering), the two right-hand sides (old numbering) and eta at the quadrature points."""
        p = self.p
        N, G, W = self.N, self.G, self.dxr
        fq = np.clip(np.einsum("ae,aeq->eq", f[self.edofs], N), 0, 1)
        eta = self.viscosity(fq)                                              # (nel, nqp)
        ur, uz = y[0:self.nu:2], y[1:self.nu:2]
        b = np.stack([np.einsum("ae,aeq->eq", ur[self.edofs], N), np.einsum("ae,aeq->eq", uz[self.edofs], N)])
        if p.supg:
            bmag = np.hypot(b[0], b[1])
            h = 0.5 * self.hK[:, None]
            tau = 1.0 / np.sqrt((2 * bmag / h) ** 2 + 9 * (4 * eta / p.rho / h ** 2) ** 2)
        else:
            tau = np.zeros_like(eta)
        Gr, Gz = G[:, 0], G[:, 1]
        cN = b[0] * Gr + b[1] * Gz                                             # (b . grad) N_a
        ew = eta * W
        E = lambda X, Y, w=ew: np.einsum("eq,aeq,beq->eab", w, X, Y, optimize=True)
        T = E(N + tau * cN, rdt * N + p.rho * cN, W)
        nel = N.shape[1]
        K = np.empty((nel, 12, 12))
        K[:, 0::2, 0::2] = 2 * E(Gr, Gr) + E(Gz, Gz) + 2 * E(N, N, eta * self.invr2W) + T
        K[:, 1::2, 1::2] = E(Gr, Gr) + 2 * E(Gz, Gz) + T
        K[:, 0::2, 1::2] = E(Gz, Gr)
        K[:, 1::2, 0::2] = E(Gr, Gz)
        Cl = np.empty((nel, 12, 3))
        tw = tau * W
        Cl[:, 0::2] = np.einsum("eq,aeq,keq->eak", tw, cN, self.Gp[:, 0])
        Cl[:, 1::2] = np.einsum("eq,aeq,keq->eak", tw, cN, self.Gp[:, 1])
        VP = -self.Bloc.transpose(0, 2, 1) + Cl
        data = np.concatenate([K.ravel(), VP.ravel(), -self.Bloc.ravel()])
        S = sp.csr_matrix((np.bincount(self.inv, weights=data, minlength=self.pat_rows.size), self.pat_cols, self.indptr),
                          shape=(self.n, self.n))
        if p.backflow > 0:
            bt = self.fb_top.interpolate(y[:self.nu]).value
            Bf = asm(backflow, self.fb_top, b=bt, beta=p.backflow, rho=p.rho).tocoo()
            S = S + sp.csr_matrix((Bf.data, (self.newidx[Bf.row], self.newidx[Bf.col])), shape=(self.n, self.n))
        # right-hand sides: rho/dt u^n . (v + tau b.grad v) and rho/dt e_z . (v + tau b.grad v)
        Nt = (N + tau * cN) * (rdt * W)
        loc = np.empty((nel, 12))
        loc[:, 0::2] = np.einsum("eq,aeq->ea", b[0], Nt)
        loc[:, 1::2] = np.einsum("eq,aeq->ea", b[1], Nt)
        b_old = np.bincount(self.gv.ravel(), weights=loc.ravel(), minlength=self.n)
        loc[:] = 0
        loc[:, 1::2] = Nt.sum(axis=2).T
        b_ez = np.bincount(self.gv.ravel(), weights=loc.ravel(), minlength=self.n)
        return S, b_old, b_ez, eta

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

    # ------------------------------------------------------------ helpers
    def velocity_nodes(self, y):
        """(2, ns): u_r and w on the P2 nodes."""
        return np.stack([y[0:self.nu:2], y[1:self.nu:2]])

    def strain_rate_nodes(self, y):
        """gdot = sqrt(2 D:D) on the P2 nodes, averaged over the elements around each node."""
        uf = self.ubn.interpolate(y[:self.nu])
        g = uf.grad
        r = self.ubn.global_coordinates().value[0]
        err, ezz = g[0][0], g[1][1]
        ett = np.where(r > 1e-9, uf.value[0] / np.maximum(r, 1e-12), err)   # u_r / r -> d u_r / dr on the axis
        erz = 0.5 * (g[0][1] + g[1][0])
        gd = np.sqrt(2 * (err ** 2 + ett ** 2 + ezz ** 2 + 2 * erz ** 2))   # (nel, 6)
        out = np.bincount(self.edofs.T.ravel(), weights=gd.ravel(), minlength=self.ns)
        return out / self.node_count

    def locate(self, x):
        """Element and barycentric coordinates (lam1, lam2) of the points x (2, n), all inside the mesh up to round-off."""
        n = x.shape[1]
        elem = -np.ones(n, dtype=np.int64)
        lam = np.zeros((2, n))
        todo = np.arange(n)
        for k in (8, 40):
            if todo.size == 0:
                break
            _, cand = self.tree.query(x[:, todo].T, k)
            best_e = cand[:, 0].copy()
            best_v = np.full(todo.size, -np.inf)
            best_l = np.zeros((2, todo.size))
            for j in range(k):
                e = cand[:, j]
                d = x[:, todo].T - self.p0[e]
                l = np.einsum("nij,nj->in", self.Jinv[e], d)
                mn = np.minimum(np.minimum(l[0], l[1]), 1 - l[0] - l[1])
                better = mn > best_v
                best_v[better], best_e[better], best_l[:, better] = mn[better], e[better], l[:, better]
            ok = best_v > -1e-9
            if k == 40:
                ok[:] = True                                    # outside (round-off at curved edges): nearest element
            elem[todo[ok]] = best_e[ok]
            lam[:, todo[ok]] = best_l[:, ok]
            todo = todo[~ok]
        # clip to the triangle
        lam = np.clip(lam, 0, 1)
        s = lam.sum(axis=0)
        lam[:, s > 1] /= s[s > 1]
        return elem, lam

    def interp_p2(self, f, x):
        """Values of the scalar P2 field f at the points x (2, n)."""
        e, (l1, l2) = self.locate(x)
        l0 = 1 - l1 - l2
        N = np.stack([l0 * (2 * l0 - 1), l1 * (2 * l1 - 1), l2 * (2 * l2 - 1), 4 * l0 * l1, 4 * l1 * l2, 4 * l0 * l2])
        return (N * f[self.edofs[:, e]]).sum(axis=0)

    def departure_points(self, y, dt):
        """x - u dt for the P2 nodes, moved back into the domain; also the mask of points that come from the inflow."""
        p = self.p
        u = self.velocity_nodes(y)
        xd = self.xs - dt * u
        xd[0] = np.abs(xd[0])                                   # mirror at the axis
        xd[0] = np.minimum(xd[0], p.Rc)
        xd[1] = np.minimum(xd[1], p.z_above)
        inflow = xd[1] < -p.z_below
        xd[1] = np.maximum(xd[1], -p.z_below)
        d = np.hypot(xd[0], xd[1])
        inb = d < p.R * (1 + 1e-9)
        xd[:, inb] *= p.R * (1 + 1e-9) / np.maximum(d[inb], 1e-12)
        return xd, inflow

    # ------------------------------------------------------------ linear solver
    def solve(self, A, rhss):
        """Solve A x = b for each b. A new LU (SuperLU) every p.lu_reuse steps; in between, GMRES preconditioned with the
        last LU (the matrix changes slowly); a fresh LU whenever GMRES needs more than p.gmres_maxit iterations."""
        p = self.p
        self.stats["steps"] += 1
        if getattr(self, "_lu", None) is not None and self._lu_age < p.lu_reuse:
            M = LinearOperator(A.shape, self._lu.solve)
            out, ok = [], True
            for b in rhss:
                it = [0]
                def cb(_):
                    it[0] += 1
                nb = np.linalg.norm(b)
                if nb == 0:
                    out.append(np.zeros_like(b)); continue
                x, info = gmres(A, b, M=M, rtol=p.gmres_rtol, atol=0.0, restart=p.gmres_maxit, maxiter=1,
                                callback=cb, callback_type="pr_norm")
                self.stats["gmres_it"] += it[0]
                if info != 0 or np.linalg.norm(A @ x - b) > 10 * p.gmres_rtol * nb:
                    ok = False
                    break
                out.append(x)
            if ok:
                self._lu_age += 1
                return out
        self._lu_age = 0
        self.stats["factorizations"] += 1
        for thresh in (0.0, 0.1, 1.0):                         # prefer the diagonal (less fill); check the residual
            self._lu = splu(A, permc_spec="COLAMD", diag_pivot_thresh=thresh)
            out = [self._lu.solve(b) for b in rhss]
            if all(np.linalg.norm(A @ x - b) <= 1e-9 * max(np.linalg.norm(b), 1e-300) for x, b in zip(out, rhss)):
                return out
            self.stats["pivot_fallbacks"] = self.stats.get("pivot_fallbacks", 0) + 1
        return out

    # ------------------------------------------------------------ time step
    def initial_state(self):
        return State(t=0.0, U=0.0, y=np.zeros(self.n), f=np.zeros(self.ns))

    def time_step(self, s: State):
        p = self.p
        u = self.velocity_nodes(s.y)
        un = np.hypot(u[0], u[1])[self.edofs].max(axis=0)       # max |u| per element
        un = np.maximum(un, abs(s.U))
        return min(p.dt_max, p.cfl * np.min(self.hK / np.maximum(un, 1e-9)))

    def step(self, s: State, forced_U=None, dt=None):
        """One time step. forced_U: keep the ball at this speed (no ball equation, no fictitious force)."""
        p = self.p
        dt = dt if dt is not None else self.time_step(s)
        rdt = p.rho / dt
        S, b_old, b_ez, eta = self.assemble(s.f, s.y, rdt)
        if forced_U is not None:
            b_ez = np.zeros(self.n)
        b0 = b_old - s.U * b_ez                                  # system: S y = b0 + U b1, y = g1 U on the Dirichlet unknowns
        b1 = b_ez
        I, D = self.I, self.D
        nI = I.size
        S_II = S[:nI, :nI].tocsc()
        g1D = self.g1[D]
        x0, x1 = self.solve(S_II, [b0[I], b1[I] - S[:nI, nI:] @ g1D])
        yP0 = np.concatenate([x0, np.zeros(D.size)])
        yP1 = np.concatenate([x1, g1D])
        Sb = S[self.ballP]
        F0 = -2 * np.pi * (Sb @ yP0 - b0[self.ball_w]).sum()
        F1 = -2 * np.pi * (Sb @ yP1 - b1[self.ball_w]).sum()
        if forced_U is None:
            m = self.m_ball                                      # inertia: the full mass of the ball (see the docstring)
            U = (m * s.U / dt + p.mu * p.g - F0) / (m / dt + F1)
        else:
            U = forced_U
        y = np.zeros(self.n)
        y[I] = x0 + U * x1
        y[D] = U * g1D
        F = F0 + U * F1
        # friction field: semi-Lagrangian advection, then exact relaxation at the new strain rate
        if p.newtonian_eta > 0:
            f = s.f
            gd = None
        else:
            gd = self.strain_rate_nodes(y)
            xd, inflow = self.departure_points(y, dt)
            fa = np.clip(self.interp_p2(s.f, xd), 0, 1)
            fa[inflow] = 0.0
            sigma = self.viscosity(fa) * gd
            if self.smooth is not None and p.ell_mode == "stress":
                sigma = np.maximum(self.smooth.solve(self.Ms @ sigma), 0.0)
            target = self.f_hat(sigma)
            if self.smooth is not None and p.ell_mode == "fhat":
                target = np.clip(self.smooth.solve(self.Ms @ target), 0.0, 1.0)
            rate = gd / p.gamma0 + 1 / p.t_r
            f = np.clip(target + (fa - target) * np.exp(-rate * dt), 0, 1)
        out = State(t=s.t + dt, U=U, y=y, f=f)
        return out, {"dt": dt, "F": F, "eta_q": eta, "gdot": gd}

    # ------------------------------------------------------------ diagnostics
    def f_shell(self, f):
        fq = self.sb.interpolate(f).value
        w = self.dxr * self.shell_q
        return float((fq * w).sum() / w.sum())
