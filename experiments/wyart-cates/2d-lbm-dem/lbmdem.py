"""Core of a 2D lattice Boltzmann (D2Q9) + discrete element (DEM) solver for dense suspensions of disks.

Not a script: imported by validate_single_disk.py and simulate_intruder.py.

Lattice units: grid spacing 1, LBM time step 1, fluid density 1. The box is periodic in x and y, or
(walls=True) periodic in x with solid no-slip walls at the bottom and top.

Walls (walls=True): fluid nodes iy = 0 .. ny-1; halfway bounce-back puts the walls at y = -1/2 and y = ny - 1/2
          (Y_LO, Y_HI below), for the fluid and for the DEM. No vertical periodic images anywhere (solid mapping,
          pair search, positions). Each disk interacts with each wall as with a flat body of infinite mass and
          radius: same repulsion, lubrication and contact law with R* = r_i (lubrication: wall at rest, so only
          the implicit diagonal term). The tangential spring of each disk-wall contact is kept in Sim.wt.
          No body force: the walls carry the intruder weight (frame "walls").

Fluid:    BGK collision, relaxation time TAU, viscosity nu = (TAU - 1/2) / 3.
Coupling: partially saturated method (PSM) of Noble & Torczynski (1998), "superposition" collision.
          The solid fraction eps of a node is a linear function of the signed distance from the node to the
          disk edge: eps = clamp(1/2 - d, 0, 1). A node holds at most 2 disks.
          The hydrodynamic radius is smaller than the contact radius (r_h = r - SHRINK). In 2D, touching disks
          close the pores, and the fluid could then not pass between them. The near field (squeeze flow in
          the gap) is added analytically as a lubrication force (below).
Body force: the intruder carries a weight W. The box is periodic, so a uniform upward force density b
          balances W (as in periodic sedimentation, zero total momentum). The fluid gets b by a velocity
          shift in the equilibrium of the BGK part, i.e. (1 - B) b per node; every disk gets
          b * (its hydrodynamic area). b = W / (sum(1 - B) + sum of disk areas), so the total external force
          is exactly zero.
DEM (critical-load model of Mari, Seto, Morris & Denn, J. Rheol. 58, 1693 (2014), in 2D):
    repulsion     F_R^ij exp(-h / LAMBDA) for gap h > 0, F_R^ij for h < 0;  F_R^ij = F_R * 2 R*_ij / a
    lubrication   normal squeeze force between two cylinders,
                  xi(h) = 3 pi / (2 sqrt 2) * eta * [(R*/h_e)^(3/2) - (R*/h_c)^(3/2)],  h_e = max(h, h_min),
                  applied for h < h_c; implicit in the velocity update (stable for small h_min)
    contact       for h < 0: linear spring k_n and dashpot; tangential spring k_t with Coulomb limit mu k_n |h|
    R*_ij = r_i r_j / (r_i + r_j)
Disk 0 is the intruder.
"""
import numpy as np
from numba import njit, prange

CX = np.array([0, 1, 0, -1, 0, 1, -1, -1, 1], dtype=np.int64)
CY = np.array([0, 0, 1, 0, -1, 1, 1, -1, -1], dtype=np.int64)
W9 = np.array([4 / 9, 1 / 9, 1 / 9, 1 / 9, 1 / 9, 1 / 36, 1 / 36, 1 / 36, 1 / 36])
OPP = np.array([0, 3, 4, 1, 2, 7, 8, 5, 6], dtype=np.int64)
C_LUB = 3 * np.pi / (2 * np.sqrt(2))
# NB: the 2D Reynolds-equation squeeze force between two cylinders (or cylinder and plane, R* = r) is
# 3 sqrt(2) pi eta U (R*/h)^(3/2) = 4 C_LUB (...); validate_walls.py confirms that the resolved LBM drag follows
# that value above h_c. Kept at C_LUB for consistency with the bulk runs; Sim(c_lub_mult=4) gives the theory value.
Y_LO = -0.5   # bottom wall position (halfway bounce-back below fluid row 0); top wall at ny - 1/2


# ---------------------------------------------------------------- fluid
def init_fluid(nx, ny):
    f = np.empty((9, ny, nx))
    for i in range(9):
        f[i] = W9[i]
    return f


@njit(parallel=True, cache=True)
def map_disks(x, y, rh, sid, seps, walls=False):
    """Solid fraction of each node: up to 2 disks per node (ids in sid, fractions in seps).
    walls: rows outside 0 .. ny-1 are not wrapped (they are behind a wall)."""
    ny, nx = sid.shape[1], sid.shape[2]
    for iy in prange(ny):
        for ix in range(nx):
            sid[0, iy, ix] = -1
            sid[1, iy, ix] = -1
            seps[0, iy, ix] = 0.0
            seps[1, iy, ix] = 0.0
    for p in range(x.shape[0]):
        r = rh[p]
        x0 = int(np.floor(x[p] - r - 1))
        x1 = int(np.ceil(x[p] + r + 1))
        y0 = int(np.floor(y[p] - r - 1))
        y1 = int(np.ceil(y[p] + r + 1))
        for jy in range(y0, y1 + 1):
            if walls and (jy < 0 or jy >= ny):
                continue
            iy = jy % ny
            dy = jy - y[p]
            for jx in range(x0, x1 + 1):
                ix = jx % nx
                dx = jx - x[p]
                e = 0.5 - (np.sqrt(dx * dx + dy * dy) - r)
                if e <= 0.0:
                    continue
                if e > 1.0:
                    e = 1.0
                if sid[0, iy, ix] < 0:
                    sid[0, iy, ix] = p
                    seps[0, iy, ix] = e
                elif sid[1, iy, ix] < 0:
                    sid[1, iy, ix] = p
                    seps[1, iy, ix] = e
                else:  # a third disk: keep the two largest fractions
                    k = 0 if seps[0, iy, ix] < seps[1, iy, ix] else 1
                    if e > seps[k, iy, ix]:
                        sid[k, iy, ix] = p
                        seps[k, iy, ix] = e


@njit(parallel=True, fastmath=True, cache=True)
def collide_stream(f, fn, sid, seps, px, py, pvx, pvy, pom, tau, by, fnode, walls=False, bx=0.0):
    """One PSM collision and push streaming step. Writes the force of each node on its disks in fnode.
    by, bx: body force density (y, x). walls: halfway bounce-back at y = -1/2 and ny - 1/2."""
    ny, nx = f.shape[1], f.shape[2]
    om = 1.0 / tau
    for iy in prange(ny):
        fl = np.empty(9)
        out = np.empty(9)
        feqf = np.empty(9)
        fequ = np.empty(9)
        feqs = np.empty(9)
        for ix in range(nx):
            rho = 0.0
            mx = 0.0
            my = 0.0
            for i in range(9):
                v = f[i, iy, ix]
                fl[i] = v
                rho += v
                mx += v * CX[i]
                my += v * CY[i]
            ux = mx / rho
            uy = my / rho
            uyf = uy + tau * by / rho
            uxf = ux + tau * bx / rho
            usq = uxf * uxf + uyf * uyf
            for i in range(9):
                cu = CX[i] * uxf + CY[i] * uyf
                feqf[i] = W9[i] * rho * (1.0 + 3.0 * cu + 4.5 * cu * cu - 1.5 * usq)
            s0 = sid[0, iy, ix]
            if s0 < 0:
                for i in range(9):
                    out[i] = fl[i] - om * (fl[i] - feqf[i])
            else:
                s1 = sid[1, iy, ix]
                e0 = seps[0, iy, ix]
                e1 = seps[1, iy, ix] if s1 >= 0 else 0.0
                et = e0 + e1
                ec = et if et < 1.0 else 1.0
                bt = ec * (tau - 0.5) / ((1.0 - ec) + (tau - 0.5))
                usq0 = ux * ux + uy * uy
                for i in range(9):
                    cu = CX[i] * ux + CY[i] * uy
                    fequ[i] = W9[i] * rho * (1.0 + 3.0 * cu + 4.5 * cu * cu - 1.5 * usq0)
                    out[i] = fl[i] - (1.0 - bt) * om * (fl[i] - feqf[i])
                for k in range(2):
                    sk = sid[k, iy, ix]
                    if sk < 0:
                        fnode[k, iy, ix, 0] = 0.0
                        fnode[k, iy, ix, 1] = 0.0
                        continue
                    bk = bt * seps[k, iy, ix] / et
                    rx = ix - px[sk]
                    rx -= nx * np.floor(rx / nx + 0.5)
                    ry = iy - py[sk]
                    ry -= ny * np.floor(ry / ny + 0.5)
                    usx = pvx[sk] - pom[sk] * ry
                    usy = pvy[sk] + pom[sk] * rx
                    usqs = usx * usx + usy * usy
                    for i in range(9):
                        cu = CX[i] * usx + CY[i] * usy
                        feqs[i] = W9[i] * rho * (1.0 + 3.0 * cu + 4.5 * cu * cu - 1.5 * usqs)
                    fx = 0.0
                    fy = 0.0
                    for i in range(9):
                        o = OPP[i]
                        om_s = fl[o] - fl[i] + feqs[i] - fequ[o]
                        out[i] += bk * om_s
                        fx -= bk * om_s * CX[i]
                        fy -= bk * om_s * CY[i]
                    fnode[k, iy, ix, 0] = fx
                    fnode[k, iy, ix, 1] = fy
            for i in range(9):
                jx = ix + CX[i]
                if jx < 0:
                    jx += nx
                elif jx >= nx:
                    jx -= nx
                jy = iy + CY[i]
                if walls:
                    if jy < 0 or jy >= ny:   # bounce back: comes back to this node, reversed
                        fn[OPP[i], iy, ix] = out[i]
                        continue
                elif jy < 0:
                    jy += ny
                elif jy >= ny:
                    jy -= ny
                fn[i, jy, jx] = out[i]


@njit(parallel=True, cache=True)
def gather_forces(x, y, rh, sid, fnode, fh, th, walls=False):
    """Hydrodynamic force and torque on each disk: sum of its node forces."""
    ny, nx = sid.shape[1], sid.shape[2]
    for p in prange(x.shape[0]):
        r = rh[p]
        x0 = int(np.floor(x[p] - r - 1))
        x1 = int(np.ceil(x[p] + r + 1))
        y0 = int(np.floor(y[p] - r - 1))
        y1 = int(np.ceil(y[p] + r + 1))
        fx = 0.0
        fy = 0.0
        tq = 0.0
        for jy in range(y0, y1 + 1):
            if walls and (jy < 0 or jy >= ny):
                continue
            iy = jy % ny
            dy = jy - y[p]
            for jx in range(x0, x1 + 1):
                ix = jx % nx
                dx = jx - x[p]
                for k in range(2):
                    if sid[k, iy, ix] == p:
                        gx = fnode[k, iy, ix, 0]
                        gy = fnode[k, iy, ix, 1]
                        fx += gx
                        fy += gy
                        tq += dx * gy - dy * gx
        fh[p, 0] = fx
        fh[p, 1] = fy
        th[p] = tq


@njit(parallel=True, cache=True)
def fluid_area_and_momentum(sid, seps, f, tau):
    """Sum over nodes of (1 - B) (the share of the body force that the fluid gets in the collision) and the
    mean fluid y velocity (weighted by 1 - eps)."""
    ny, nx = sid.shape[1], sid.shape[2]
    area_b = np.zeros(ny)
    area = np.zeros(ny)
    mom = np.zeros(ny)
    for iy in prange(ny):
        for ix in range(nx):
            e = seps[0, iy, ix] + seps[1, iy, ix]
            if e > 1.0:
                e = 1.0
            b = e * (tau - 0.5) / ((1.0 - e) + (tau - 0.5))
            my = f[2, iy, ix] + f[5, iy, ix] + f[6, iy, ix] - f[4, iy, ix] - f[7, iy, ix] - f[8, iy, ix]
            area_b[iy] += 1.0 - b
            area[iy] += 1.0 - e
            mom[iy] += (1.0 - e) * my
    return area_b.sum(), mom.sum() / area.sum()


# ---------------------------------------------------------------- DEM
@njit(cache=True)
def build_pairs(x, y, r, lx, ly, gap_cut, old_start, old_j, old_tx, old_ty, ly_img=0.0):
    """Neighbour pairs (i < j) with gap < gap_cut, in CSR order of i. Carries the tangential spring over.
    ly_img: period used for the minimum image in y (0: ly; a huge value: no vertical images, walls)."""
    if ly_img == 0.0:
        ly_img = ly
    n = x.shape[0]
    rmax = r[1:].max()
    cell = 2 * rmax + gap_cut
    ncx = max(3, int(lx // cell))
    ncy = max(3, int(ly // cell))
    csx = lx / ncx
    csy = ly / ncy
    head = -np.ones(ncx * ncy, dtype=np.int64)
    nxt = -np.ones(n, dtype=np.int64)
    for p in range(1, n):
        cx = int(x[p] / csx) % ncx
        cy = int(y[p] / csy) % ncy
        c = cy * ncx + cx
        nxt[p] = head[c]
        head[c] = p
    cap = 8 * n + 64
    pj = np.empty(cap, dtype=np.int64)
    tx = np.zeros(cap)
    ty = np.zeros(cap)
    start = np.zeros(n + 1, dtype=np.int64)
    m = 0
    buf = np.empty(n, dtype=np.int64)
    all_j = np.arange(1, n)
    for i in range(n):
        start[i] = m
        if i == 0:
            cands = all_j
        else:
            cx = int(x[i] / csx) % ncx
            cy = int(y[i] / csy) % ncy
            nb = 0
            for ddy in range(-1, 2):
                for ddx in range(-1, 2):
                    c = ((cy + ddy) % ncy) * ncx + (cx + ddx) % ncx
                    q = head[c]
                    while q >= 0:
                        if q > i:
                            buf[nb] = q
                            nb += 1
                        q = nxt[q]
            cands = buf[:nb]
        for j in cands:
            dx = x[j] - x[i]
            dx -= lx * np.floor(dx / lx + 0.5)
            dy = y[j] - y[i]
            dy -= ly_img * np.floor(dy / ly_img + 0.5)
            h = np.sqrt(dx * dx + dy * dy) - r[i] - r[j]
            if h < gap_cut:
                if m >= cap:
                    cap2 = 2 * cap
                    pj2 = np.empty(cap2, dtype=np.int64)
                    pj2[:m] = pj[:m]
                    tx2 = np.zeros(cap2)
                    tx2[:m] = tx[:m]
                    ty2 = np.zeros(cap2)
                    ty2[:m] = ty[:m]
                    pj, tx, ty, cap = pj2, tx2, ty2, cap2
                pj[m] = j
                for q in range(old_start[i], old_start[i + 1]):
                    if old_j[q] == j:
                        tx[m] = old_tx[q]
                        ty[m] = old_ty[q]
                        break
                m += 1
    start[n] = m
    return start, pj[:m].copy(), tx[:m].copy(), ty[:m].copy()


@njit(cache=True)
def dem_substeps(x, y, vx, vy, om, yun, r, m, inertia, fh, th, ext_y, start, pj, tx, ty,
                 lx, ly, nsub, dt, a, fr, lam, eta, h_min, h_c, kn, kt, gn_frac, mu, diag,
                 walls, y_lo, y_hi, wt, c_lub):
    """Advance the disks by nsub DEM sub-steps of length dt. Hydrodynamic force fh, th is held fixed.

    walls: flat walls at y = y_lo and y_hi (no vertical images); wt[i, w, :] tangential spring of disk i on
    wall w (0 bottom, 1 top). c_lub: prefactor of the lubrication law (C_LUB by default).

    diag (filled at the last sub-step):
      0..3  y force on the intruder: contact normal, contact tangential, repulsion, lubrication
      4     contacts (h < 0) with the intruder
      5,6   contacts (h < 0) / pairs with h < 0.1 a, in the ring R < dist < R + 6a around the intruder
      7,8   the same in the whole box
      9     sliding contacts (|F_t| = mu F_n) in the ring
      10    mean contact normal force near the intruder (ring), in units of F_R
      11    max overlap / a
      walls only (forces of the wall on the disks, y component: repulsion + contact + lubrication):
      12    bottom wall, all disks           13  bottom wall, disks with |x - x_intruder| < 2 R
      14    disks touching the bottom wall (h < 0)   15  the same, |x - x_intruder| < 2 R
      16    bottom wall on the intruder itself       17  top wall, all disks
      18    max overlap with a wall / a
    """
    ly_img = 1e30 if walls else ly
    n = x.shape[0]
    npair = pj.shape[0]
    fx = np.zeros(n)
    fy = np.zeros(n)
    tq = np.zeros(n)
    xxx = np.zeros(n)
    xxy = np.zeros(n)
    xyy = np.zeros(n)
    ex = np.zeros(n)
    ey = np.zeros(n)
    ipair = np.empty(npair, dtype=np.int64)
    for i in range(n):
        for q in range(start[i], start[i + 1]):
            ipair[q] = i
    ring = r[0] + 6 * a
    for s in range(nsub):
        last = s == nsub - 1
        if last:
            for k in range(diag.shape[0]):
                diag[k] = 0.0
        for i in range(n):
            fx[i] = fh[i, 0]
            fy[i] = fh[i, 1] + ext_y[i]
            tq[i] = th[i]
            xxx[i] = 0.0
            xxy[i] = 0.0
            xyy[i] = 0.0
            ex[i] = 0.0
            ey[i] = 0.0
        for q in range(npair):
            i = ipair[q]
            j = pj[q]
            dx = x[j] - x[i]
            dx -= lx * np.floor(dx / lx + 0.5)
            dy = y[j] - y[i]
            dy -= ly_img * np.floor(dy / ly_img + 0.5)
            d = np.sqrt(dx * dx + dy * dy)
            nx_ = dx / d
            ny_ = dy / d
            h = d - r[i] - r[j]
            rs = r[i] * r[j] / (r[i] + r[j])
            # repulsion
            frij = fr * 2 * rs / a
            frep = frij * np.exp(-h / lam) if h > 0 else frij
            fx[i] -= frep * nx_
            fy[i] -= frep * ny_
            fx[j] += frep * nx_
            fy[j] += frep * ny_
            # lubrication (implicit along the normal)
            xi = 0.0
            if h < h_c:
                he = h if h > h_min else h_min
                xi = c_lub * eta * ((rs / he) ** 1.5 - (rs / h_c) ** 1.5)
                xxx[i] += xi * nx_ * nx_
                xxy[i] += xi * nx_ * ny_
                xyy[i] += xi * ny_ * ny_
                xxx[j] += xi * nx_ * nx_
                xxy[j] += xi * nx_ * ny_
                xyy[j] += xi * ny_ * ny_
                vnj = vx[j] * nx_ + vy[j] * ny_
                vni = vx[i] * nx_ + vy[i] * ny_
                ex[i] += xi * vnj * nx_
                ey[i] += xi * vnj * ny_
                ex[j] += xi * vni * nx_
                ey[j] += xi * vni * ny_
            # contact
            fcn = 0.0
            ftx = 0.0
            fty = 0.0
            slide = False
            if h < 0:
                tx_ = -ny_
                ty_ = nx_
                rvx = vx[j] - om[j] * r[j] * tx_ - vx[i] - om[i] * r[i] * tx_
                rvy = vy[j] - om[j] * r[j] * ty_ - vy[i] - om[i] * r[i] * ty_
                vn = rvx * nx_ + rvy * ny_
                mred = m[i] * m[j] / (m[i] + m[j])
                gn = gn_frac * 2 * np.sqrt(kn * mred)
                fs = kn * (-h)
                fcn = fs - gn * vn
                if fcn < 0:
                    fcn = 0.0
                if mu > 0:
                    vtx = rvx - vn * nx_
                    vty = rvy - vn * ny_
                    sx = tx[q] + vtx * dt
                    sy = ty[q] + vty * dt
                    sn = sx * nx_ + sy * ny_
                    sx -= sn * nx_
                    sy -= sn * ny_
                    ss = np.sqrt(sx * sx + sy * sy)
                    fmax = mu * fs
                    if kt * ss > fmax:
                        sc = fmax / (kt * ss)
                        sx *= sc
                        sy *= sc
                        slide = True
                    tx[q] = sx
                    ty[q] = sy
                    ftx = kt * sx
                    fty = kt * sy
                else:
                    tx[q] = 0.0
                    ty[q] = 0.0
                fx[i] += -fcn * nx_ + ftx
                fy[i] += -fcn * ny_ + fty
                fx[j] += fcn * nx_ - ftx
                fy[j] += fcn * ny_ - fty
                tqc = nx_ * fty - ny_ * ftx
                tq[i] += r[i] * tqc
                tq[j] += r[j] * tqc
            else:
                tx[q] = 0.0
                ty[q] = 0.0
            if last:
                if i == 0:
                    diag[0] += -fcn * ny_
                    diag[1] += fty
                    diag[2] += -frep * ny_
                    vnj = vx[j] * nx_ + vy[j] * ny_
                    vni = vx[i] * nx_ + vy[i] * ny_
                    diag[3] += xi * (vnj - vni) * ny_
                    if h < 0:
                        diag[4] += 1
                else:
                    if h < 0.1 * a:
                        mxp = x[i] + 0.5 * dx - x[0]
                        mxp -= lx * np.floor(mxp / lx + 0.5)
                        myp = y[i] + 0.5 * dy - y[0]
                        myp -= ly_img * np.floor(myp / ly_img + 0.5)
                        inring = mxp * mxp + myp * myp < ring * ring
                        diag[8] += 1
                        if h < 0:
                            diag[7] += 1
                            if -h / a > diag[11]:
                                diag[11] = -h / a
                        if inring:
                            diag[6] += 1
                            if h < 0:
                                diag[5] += 1
                                diag[10] += fcn / fr
                                if slide:
                                    diag[9] += 1
        if walls:
            for i in range(n):
                for w in range(2):
                    if w == 0:
                        h = y[i] - r[i] - y_lo
                        nw = -1.0          # unit normal from the disk centre to the wall (y component)
                    else:
                        h = y_hi - y[i] - r[i]
                        nw = 1.0
                    if h >= h_c:
                        wt[i, w, 0] = 0.0
                        wt[i, w, 1] = 0.0
                        continue
                    rs = r[i]
                    frij = fr * 2 * rs / a
                    frep = frij * np.exp(-h / lam) if h > 0 else frij
                    fwy = -frep * nw          # y force of the wall on the disk
                    he = h if h > h_min else h_min
                    xi = c_lub * eta * ((rs / he) ** 1.5 - (rs / h_c) ** 1.5)
                    xyy[i] += xi               # wall at rest: implicit term only (normal along y)
                    if h < 0:
                        # contact point velocity relative to the wall, tangent t = (-nw, 0)
                        rvx = -vx[i] - om[i] * r[i] * (-nw)
                        rvy = -vy[i]
                        vn = rvy * nw
                        gn = gn_frac * 2 * np.sqrt(kn * m[i])
                        fs = kn * (-h)
                        fcn = fs - gn * vn
                        if fcn < 0:
                            fcn = 0.0
                        ftx = 0.0
                        if mu > 0:
                            sx = wt[i, w, 0] + rvx * dt
                            fmax = mu * fs
                            if kt * abs(sx) > fmax:
                                sx = fmax / kt * np.sign(sx)
                            wt[i, w, 0] = sx
                            ftx = kt * sx
                        else:
                            wt[i, w, 0] = 0.0
                        fwy += -fcn * nw
                        fx[i] += ftx
                        tq[i] += r[i] * (-nw * ftx)
                        if last and -h / a > diag[18]:
                            diag[18] = -h / a
                    else:
                        wt[i, w, 0] = 0.0
                    fy[i] += fwy
                    if last:
                        fl = fwy - xi * vy[i]   # include the (implicit) lubrication force, at the current velocity
                        if w == 0:
                            diag[12] += fl
                            ddx = x[i] - x[0]
                            ddx -= lx * np.floor(ddx / lx + 0.5)
                            near = abs(ddx) < 2 * r[0]
                            if near:
                                diag[13] += fl
                            if h < 0:
                                diag[14] += 1
                                if near:
                                    diag[15] += 1
                            if i == 0:
                                diag[16] += fl
                        else:
                            diag[17] += fl
        if last and diag[5] > 0:
            diag[10] /= diag[5]
        # velocity update: (m + dt Xi) v' = m v + dt (F + E)
        for i in range(n):
            a11 = m[i] + dt * xxx[i]
            a12 = dt * xxy[i]
            a22 = m[i] + dt * xyy[i]
            b1 = m[i] * vx[i] + dt * (fx[i] + ex[i])
            b2 = m[i] * vy[i] + dt * (fy[i] + ey[i])
            det = a11 * a22 - a12 * a12
            vx[i] = (a22 * b1 - a12 * b2) / det
            vy[i] = (a11 * b2 - a12 * b1) / det
            om[i] += dt * tq[i] / inertia[i]
            x[i] += vx[i] * dt
            y[i] += vy[i] * dt
            yun[i] += vy[i] * dt
            if x[i] < 0:
                x[i] += lx
            elif x[i] >= lx:
                x[i] -= lx
            if not walls:
                if y[i] < 0:
                    y[i] += ly
                elif y[i] >= ly:
                    y[i] -= ly


# ---------------------------------------------------------------- packing
@njit(parallel=True, cache=True)
def _soft_forces(x, y, r, lx, ly, fx, fy, walls, y_lo, y_hi):
    """Harmonic overlap forces (periodic in x; in y periodic, or flat walls at y_lo, y_hi)."""
    n = x.shape[0]
    ly_img = 1e30 if walls else ly
    for i in prange(n):
        gx = 0.0
        gy = 0.0
        for j in range(n):
            if j == i:
                continue
            dx = x[j] - x[i]
            dx -= lx * np.floor(dx / lx + 0.5)
            dy = y[j] - y[i]
            dy -= ly_img * np.floor(dy / ly_img + 0.5)
            s = r[i] + r[j]
            d2 = dx * dx + dy * dy
            if d2 < s * s:
                d = np.sqrt(d2)
                ov = s - d
                gx -= ov * dx / d
                gy -= ov * dy / d
        if walls:
            ov = y_lo + r[i] - y[i]
            if ov > 0:
                gy += ov
            ov = y[i] + r[i] - y_hi
            if ov > 0:
                gy -= ov
        fx[i] = gx
        fy[i] = gy


@njit(cache=True)
def _max_overlap(x, y, r, lx, ly, walls, y_lo, y_hi):
    n = x.shape[0]
    ly_img = 1e30 if walls else ly
    mo = 0.0
    for i in range(n):
        if walls:
            mo = max(mo, y_lo + r[i] - y[i], y[i] + r[i] - y_hi)
        for j in range(i + 1, n):
            dx = x[j] - x[i]
            dx -= lx * np.floor(dx / lx + 0.5)
            dy = y[j] - y[i]
            dy -= ly_img * np.floor(dy / ly_img + 0.5)
            ov = r[i] + r[j] - np.sqrt(dx * dx + dy * dy)
            if ov > mo:
                mo = ov
    return mo


@njit(cache=True)
def _relax(x, y, r, r_target, lx, ly, n_grow, n_relax, step, walls, y_lo, y_hi):
    n = x.shape[0]
    fx = np.zeros(n)
    fy = np.zeros(n)
    rr = r.copy()
    for it in range(n_grow + n_relax):
        s = min(1.0, 0.5 + 0.5 * it / max(n_grow, 1))
        for i in range(n):
            rr[i] = r_target[i] * s
        rr[0] = r_target[0]
        _soft_forces(x, y, rr, lx, ly, fx, fy, walls, y_lo, y_hi)
        for i in range(1, n):
            x[i] = (x[i] + step * fx[i]) % lx
            if walls:
                y[i] = min(max(y[i] + step * fy[i], y_lo), y_hi)
            else:
                y[i] = (y[i] + step * fy[i]) % ly
    return rr


def make_packing(lx, ly, a, ratio, r_int, phi, seed, inflate=1.01, walls=False, y_int=None):
    """Random bidisperse packing (50/50 by number, radii a and ratio*a) at area fraction phi of the
    small disks in the box minus the intruder. The intruder (disk 0) sits at (lx/2, y_int), default 0.75 ly.
    walls: flat walls at y = Y_LO and ly + Y_LO (bottom/top fluid walls of a box with ly rows); the box area
    lx * ly is the area between the walls. Returns x, y, r and the max overlap (disk-disk and disk-wall)."""
    rng = np.random.default_rng(seed)
    y_lo, y_hi = (Y_LO, ly + Y_LO) if walls else (0.0, ly)
    if y_int is None:
        y_int = 0.75 * ly
    area = lx * ly - np.pi * r_int**2
    mean_a = np.pi * a**2 * (1 + ratio**2) / 2
    n_small = int(round(phi * area / mean_a))
    radii = np.where(np.arange(n_small) % 2 == 0, a, ratio * a)
    rng.shuffle(radii)
    r = np.concatenate([[r_int], radii]).astype(float)
    x = np.empty(n_small + 1)
    y = np.empty(n_small + 1)
    x[0], y[0] = lx / 2, y_int
    k = 1
    while k <= n_small:
        px, py = rng.uniform(0, lx), rng.uniform(y_lo, y_hi)
        dx = px - x[0]
        dy = py - y[0] if walls else (py - y[0] + ly / 2) % ly - ly / 2
        if dx * dx + dy * dy > (r_int + ratio * a) ** 2:
            x[k], y[k] = px, py
            k += 1
    r_t = r * inflate
    r_t[0] = r[0] * inflate
    _relax(x, y, r_t.copy(), r_t, lx, ly, 3000, 3000, 0.2, walls, y_lo, y_hi)
    ov = _max_overlap(x, y, r, lx, ly, walls, y_lo, y_hi)
    return x, y, r, ov


class Sim:
    """State and parameters of one LBM-DEM run. Disk 0 is the intruder.

    frame: "zero_momentum" or "suspension" (periodic box, see _body_force_density) or "walls" (no-slip walls at
    y = Y_LO and ny + Y_LO, no body force; the walls carry the weight). c_lub_mult multiplies the lubrication
    prefactor C_LUB (sensitivity checks)."""

    def __init__(self, nx, ny, x, y, r, rho_p, rho_int, weight, tau=1.0, shrink=0.8, a=4.0,
                 fr=1e-3, lam=0.08, h_min=0.04, h_c=2.0, kn=0.5, kt_frac=0.5, gn_frac=0.2,
                 mu=1.0, nsub=4, lub=True, backend="cpu", frame="zero_momentum", c_lub_mult=1.0):
        self.nx, self.ny = nx, ny
        self.lx, self.ly = float(nx), float(ny)
        self.x, self.y = x.astype(float).copy(), y.astype(float).copy()
        self.r = r.astype(float).copy()
        self.n = len(r)
        self.rh = np.maximum(self.r - shrink, 0.5)
        self.m = rho_p * np.pi * self.r**2
        self.m[0] = rho_int * np.pi * self.r[0] ** 2
        self.inertia = 0.5 * self.m * self.r**2
        self.vx = np.zeros(self.n)
        self.vy = np.zeros(self.n)
        self.om = np.zeros(self.n)
        self.yun = self.y.copy()
        self.tau = tau
        self.eta = (tau - 0.5) / 3.0
        self.a, self.fr, self.lam = a, fr, lam
        self.h_min, self.h_c = h_min, h_c
        self.kn, self.kt, self.gn_frac, self.mu = kn, kt_frac * kn, gn_frac, mu
        self.nsub = nsub
        self.lub = lub
        self.weight = weight
        self.backend = backend
        self.walls = frame == "walls"
        self.y_lo, self.y_hi = Y_LO, ny + Y_LO
        self.wt = np.zeros((self.n, 2, 2))
        self.c_lub = C_LUB * c_lub_mult
        if backend == "gpu":
            from lbm_gpu import FluidGPU
            self.gpu = FluidGPU(nx, ny, self.n, tau, self.rh[1:].max() if self.n > 1 else 1.0, self.rh[0],
                                walls=self.walls)
        else:
            self.f = init_fluid(nx, ny)
            self.fn = np.empty_like(self.f)
            self.sid = np.empty((2, ny, nx), dtype=np.int32)
            self.seps = np.empty((2, ny, nx))
            self.fnode = np.zeros((2, ny, nx, 2))
        self.fh = np.zeros((self.n, 2))
        self.th = np.zeros(self.n)
        self.ah = np.pi * self.rh**2
        self.start = np.zeros(self.n + 1, dtype=np.int64)
        self.pj = np.zeros(0, dtype=np.int64)
        self.tx = np.zeros(0)
        self.ty = np.zeros(0)
        self.diag = np.zeros(19)
        self.by = 0.0 if self.walls else weight / (nx * ny)
        self.frame = frame
        self.f_int = weight          # y force of the suspension on the intruder (previous step)
        self.relax_frame = 2000.0    # steps; feedback that keeps the suspension momentum at zero
        self.t = 0
        self.u_fluid = 0.0
        self.u_max = 0.0       # max fluid speed (GPU backend only), for the Mach number check
        self.drho_max = 0.0    # max |rho - 1| (GPU backend only), compressibility check

    def step(self):
        if self.backend == "gpu":
            self.fh, self.th, afl, self.u_fluid = self.gpu.step(self.x, self.y, self.vx, self.vy, self.om, self.rh,
                                                                self.by)
            self.u_max, self.drho_max = self.gpu.u_max, self.gpu.drho_max
            by_used = self.by
            self.by = self._body_force_density(afl)   # for the next step
        else:
            by_used = self._fluid_step_cpu()
        ext = by_used * self.ah
        if self.frame == "suspension":
            ext[0] = 0.0
        ext[0] -= self.weight
        self._dem(ext)
        d = self.diag
        self.f_int = self.fh[0, 1] + d[0] + d[1] + d[2] + d[3]
        self.t += 1

    def _body_force_density(self, afl):
        """Upward body force density b.

        zero_momentum: total b = W on fluid + all disks (periodic sedimentation: total momentum stays zero).
        suspension:    total b on fluid + suspension disks (not the intruder) = the force of the suspension on
                       the intruder, minus a slow feedback on the suspension momentum. The suspension stays at
                       rest on average, as in a large container held by its walls; the intruder momentum
                       changes by -W + (force of the suspension on it).
        afl = sum over nodes of (1 - B), the share of b that the fluid receives.
        """
        if self.frame == "walls":
            return 0.0
        if self.frame == "zero_momentum":
            return self.weight / (afl + self.ah.sum())
        p_rest = float((self.m[1:] * self.vy[1:]).sum()) + self.u_fluid * (self.lx * self.ly - self.ah[1:].sum())
        return (self.f_int - p_rest / self.relax_frame) / (afl + self.ah[1:].sum())

    def _fluid_step_cpu(self):
        map_disks(self.x, self.y, self.rh, self.sid, self.seps, self.walls)
        afl, self.u_fluid = fluid_area_and_momentum(self.sid, self.seps, self.f, self.tau)
        self.by = self._body_force_density(afl)
        collide_stream(self.f, self.fn, self.sid, self.seps, self.x, self.y, self.vx, self.vy, self.om,
                       self.tau, self.by, self.fnode, self.walls)
        self.f, self.fn = self.fn, self.f
        gather_forces(self.x, self.y, self.rh, self.sid, self.fnode, self.fh, self.th, self.walls)
        return self.by

    def _dem(self, ext):
        if self.n > 1:
            self.start, self.pj, self.tx, self.ty = build_pairs(
                self.x, self.y, self.r, self.lx, self.ly, self.h_c + 0.5, self.start, self.pj, self.tx, self.ty,
                1e30 if self.walls else self.ly)
        dt = 1.0 / self.nsub
        eta_lub = self.eta if self.lub else 0.0
        dem_substeps(self.x, self.y, self.vx, self.vy, self.om, self.yun, self.r, self.m, self.inertia,
                     self.fh, self.th, ext, self.start, self.pj, self.tx, self.ty, self.lx, self.ly,
                     self.nsub, dt, self.a, self.fr, self.lam, eta_lub, self.h_min, self.h_c,
                     self.kn, self.kt, self.gn_frac, self.mu, self.diag,
                     self.walls, self.y_lo, self.y_hi, self.wt, self.c_lub)
