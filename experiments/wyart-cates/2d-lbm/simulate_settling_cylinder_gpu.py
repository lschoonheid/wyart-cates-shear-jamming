"""Settling cylinder in a Wyart-Cates fluid, LBM: the same algorithm as simulate_settling_cylinder.py, on the GPU.

Question: same as simulate_settling_cylinder.py, but fast enough for finer grids and longer times.

Run:  uv run simulate_settling_cylinder_gpu.py [same options as simulate_settling_cylinder.py] [--arch vulkan]
Out:  settle_<tag>_gpu.json and settle_<tag>_gpu.png next to this script (same format as the CPU version).

Algorithm, model, parameters, boundaries and coupling: see the docstring of simulate_settling_cylinder.py,
lbm_core.py and wc_lbm.py. This file is a line-by-line port to Taichi (f64 on the Vulkan backend). One time step is
ONE kernel launch (force, disc update, stream/collide, covering, f step run in order inside it). All
fields and the disc state (position, velocity, force) stay on the GPU; the host reads them only at the
record interval (every 0.2 ms), and does the moving-window shift then (by an integer number of rows).
Differences to the CPU version: (1) the window is shifted at the record interval, not every step, so the
disc can sit up to about one node below its target position; (2) exp/log/pow in the f relaxation are
evaluated in f32 (the Vulkan GLSL extended instructions have no f64 versions); (3) the option --ell
(nonlocal f_hat, see simulate_settling_cylinder.py) exists only here.
"""
import json
import time
from pathlib import Path

import numpy as np
import taichi as ti

import simulate_settling_cylinder as cpu
import wc_lbm as wc

HERE = Path(__file__).resolve().parent
CXL = [0, 1, 0, -1, 0, 1, -1, -1, 1]
CYL = [0, 0, 1, 0, -1, 1, 1, -1, -1]
WTL = [4 / 9, 1 / 9, 1 / 9, 1 / 9, 1 / 9, 1 / 36, 1 / 36, 1 / 36, 1 / 36]
OPL = [0, 3, 4, 1, 2, 7, 8, 5, 6]
MXL = [0, 3, 2, 1, 4, 6, 5, 8, 7]
# disc state vector
S_XC, S_YC, S_U, S_UPREV, S_F0X, S_F0Y, S_KYY, S_IMP, S_YCNEW = range(9)


def build(nx, ny, R, lam, p_np, M, W, VM, sym=False, npass=0):
    CX = ti.Vector(CXL, dt=ti.i32)
    CY = ti.Vector(CYL, dt=ti.i32)
    WT = ti.Vector(WTL, dt=ti.f64)
    f_a = ti.field(ti.f64, shape=(9, ny, nx))
    f_b = ti.field(ti.f64, shape=(9, ny, nx))
    tau = ti.field(ti.f64, shape=(ny, nx))
    phi_a = ti.field(ti.f64, shape=(ny, nx))
    phi_b = ti.field(ti.f64, shape=(ny, nx))
    rho = ti.field(ti.f64, shape=(ny, nx))
    ux = ti.field(ti.f64, shape=(ny, nx))
    uy = ti.field(ti.f64, shape=(ny, nx))
    gd = ti.field(ti.f64, shape=(ny, nx))
    s_a = ti.field(ti.f64, shape=(ny, nx))       # local stress, then smoothed (nonlocal option)
    s_b = ti.field(ti.f64, shape=(ny, nx))
    s_res = s_a if npass % 2 == 0 else s_b
    st = ti.field(ti.f64, shape=16)
    P = ti.field(ti.f64, shape=len(p_np))
    P.from_numpy(p_np)
    r2 = R * R
    nb = int(2 * R + 8)
    tau0 = 3.0 * float(wc.viscosity(0.0, p_np)) * p_np[wc.P_NUCONV] + 0.5

    @ti.func
    def solid(i, j, xc, yc):
        dx = i + 0.5 - xc
        dy = j + 0.5 - yc
        return dx * dx + dy * dy < r2

    @ti.func
    def feq(k: ti.template(), r, vx, vy):
        cu = CX[k] * vx + CY[k] * vy
        return WT[k] * r * (1.0 + 3.0 * cu + 4.5 * cu * cu - 1.5 * (vx * vx + vy * vy))

    @ti.kernel
    def init():
        for j, i in tau:
            for k in ti.static(range(9)):
                f_a[k, j, i] = WT[k]
            tau[j, i] = tau0
            phi_a[j, i] = 0.0
            rho[j, i] = 1.0
            ux[j, i] = 0.0
            uy[j, i] = 0.0

    @ti.func
    def force_and_update(fin: ti.template()):
        xc, yc = st[S_XC], st[S_YC]
        st[S_F0X] = 0.0
        st[S_F0Y] = 0.0
        st[S_KYY] = 0.0
        j0 = ti.cast(yc - R, ti.i32) - 3
        i0 = ti.cast(xc - R, ti.i32) - 3
        for jj, ii in ti.ndrange(nb, nb):
            j = j0 + jj
            i = i0 + ii
            if 0 <= j < ny and 0 <= i < nx and not solid(i, j, xc, yc):
                for k in ti.static(range(1, 9)):
                    si = i - CX[k]
                    sj = j - CY[k]
                    if ti.static(sym):
                        if si < 0:
                            si = -si - 1
                    if 0 <= si < nx and 0 <= sj < ny and solid(si, sj, xc, yc):
                        fo = fin[OPL[k], j, i]
                        ti.atomic_add(st[S_F0X], -2.0 * CX[k] * fo)
                        ti.atomic_add(st[S_F0Y], -2.0 * CY[k] * fo)
                        ti.atomic_add(st[S_KYY], 6.0 * WT[k] * CY[k] * CY[k])

    @ti.func
    def particle_update():
        for _ in range(1):
            U = st[S_U]
            acc = U - st[S_UPREV]
            st[S_UPREV] = U
            st[S_U] = (M * U + st[S_F0Y] + W + VM * acc) / (M + st[S_KYY] + VM)
            st[S_YCNEW] = st[S_YC] + st[S_U]
            st[S_IMP] = 0.0

    @ti.func
    def stream_collide(fin: ti.template(), fout: ti.template()):
        xc, yc, ub = st[S_XC], st[S_YC], st[S_U]
        for j, i in tau:
            if solid(i, j, xc, yc):
                for k in ti.static(range(9)):
                    fout[k, j, i] = 0.0
                rho[j, i] = 1.0
                ux[j, i] = 0.0
                uy[j, i] = ub
                gd[j, i] = 0.0
            else:
                fl = ti.Vector([0.0] * 9, dt=ti.f64)
                for k in ti.static(range(9)):
                    si = i - CX[k]
                    sj = j - CY[k]
                    ko = ti.static(OPL[k])
                    if ti.static(sym) and si < 0:
                        sj2 = j - CY[k]
                        if sj2 < 0 or sj2 >= ny:
                            fl[k] = fin[ko, j, i]
                        elif solid(i, sj2, xc, yc):
                            fl[k] = fin[ko, j, i] + 6.0 * WT[k] * CY[k] * ub
                        else:
                            fl[k] = fin[ti.static(MXL[k]), sj2, i]
                    elif si < 0 or si >= nx:
                        fl[k] = fin[ko, j, i]
                    elif sj < 0:
                        fl[k] = fin[ko, j, i]
                    elif sj >= ny:
                        fl[k] = feq(k, 1.0, ux[j, i], uy[j, i])
                    elif solid(si, sj, xc, yc):
                        fl[k] = fin[ko, j, i] + 6.0 * WT[k] * CY[k] * ub
                    else:
                        fl[k] = fin[k, sj, si]
                r = fl.sum()
                jx = 0.0
                jy = 0.0
                for k in ti.static(range(9)):
                    jx += fl[k] * CX[k]
                    jy += fl[k] * CY[k]
                vx = jx / r
                vy = jy / r
                tp = tau[j, i]
                wp = 1.0 / tp
                wm = 1.0 / (0.5 + lam / (tp - 0.5))
                pxx = 0.0
                pyy = 0.0
                pxy = 0.0
                for k in ti.static(range(9)):
                    fn = fl[k] - feq(k, r, vx, vy)
                    pxx += fn * CX[k] * CX[k]
                    pyy += fn * CY[k] * CY[k]
                    pxy += fn * CX[k] * CY[k]
                c = -1.5 / (r * tp)
                sxx = c * pxx
                syy = c * pyy
                sxy = c * pxy
                gd[j, i] = ti.sqrt(2.0 * (sxx * sxx + syy * syy + 2.0 * sxy * sxy))
                rho[j, i] = r
                ux[j, i] = vx
                uy[j, i] = vy
                for k in ti.static(range(9)):
                    ko = ti.static(OPL[k])
                    if ti.static(ko >= k):
                        fe_k = feq(k, r, vx, vy)
                        fe_o = feq(ko, r, vx, vy)
                        dp = -wp * (0.5 * (fl[k] + fl[ko]) - 0.5 * (fe_k + fe_o))
                        dm = -wm * (0.5 * (fl[k] - fl[ko]) - 0.5 * (fe_k - fe_o))
                        fout[k, j, i] = fl[k] + dp + dm
                        if ti.static(ko != k):
                            fout[ko, j, i] = fl[ko] + dp - dm

    @ti.func
    def move(fout: ti.template()):
        xc, yo, yn, ub = st[S_XC], st[S_YC], st[S_YCNEW], st[S_U]
        j0 = ti.cast(ti.min(yo, yn) - R, ti.i32) - 3
        i0 = ti.cast(xc - R, ti.i32) - 3
        for jj, ii in ti.ndrange(nb + 2, nb):
            j = j0 + jj
            i = i0 + ii
            if 0 <= j < ny and 0 <= i < nx:
                was = solid(i, j, xc, yo)
                now = solid(i, j, xc, yn)
                if now and not was:
                    ti.atomic_add(st[S_IMP], rho[j, i] * uy[j, i])
                elif was and not now:
                    s = 0.0
                    n = 0
                    for k in ti.static(range(1, 9)):
                        si = i + CX[k]
                        sj = j + CY[k]
                        if 0 <= si < nx and 0 <= sj < ny and not solid(si, sj, xc, yo):
                            s += rho[sj, si]
                            n += 1
                    r = 1.0
                    if n > 0:
                        r = s / n
                    for k in ti.static(range(9)):
                        fout[k, j, i] = feq(k, r, 0.0, ub)
                    ti.atomic_add(st[S_IMP], -r * ub)

    @ti.func
    def finish_move():
        for _ in range(1):
            st[S_U] += st[S_IMP] / (M + VM)
            st[S_YC] = st[S_YCNEW]

    @ti.func
    def eta_of(fv):
        phij = P[wc.P_PHI_M] * fv + P[wc.P_PHI_0] * (1.0 - fv)
        x = ti.min(P[wc.P_PHI] / phij, P[wc.P_XCAP])
        return P[wc.P_ETA_S] / ((1.0 - x) * (1.0 - x))

    @ti.func
    def minmod(a, b):
        res = 0.0
        if a * b > 0.0:
            res = a if ti.abs(a) < ti.abs(b) else b
        return res

    @ti.func
    def valid(i, j, xc, yc):
        return 0 <= i < nx and 0 <= j < ny and not solid(i, j, xc, yc)

    @ti.func
    def val(ph: ti.template(), i, j, xc, yc, fb):
        v = fb
        if valid(i, j, xc, yc):
            v = ph[j, i]
        return v

    @ti.func
    def face(ph: ti.template(), i, j, di: ti.template(), dj: ti.template(), xc, yc):
        ni = i + di
        nj = j + dj
        p0 = ph[j, i]
        uf = 0.0
        pf = p0
        if nj >= ny:
            uf = uy[j, i]
        elif valid(ni, nj, xc, yc):
            if ti.static(di != 0):
                uf = 0.5 * (ux[j, i] + ux[nj, ni])
            else:
                uf = 0.5 * (uy[j, i] + uy[nj, ni])
            p1 = ph[nj, ni]
            if uf >= 0.0:
                pu = val(ph, i - di, j - dj, xc, yc, p0)
                pf = p0 + 0.5 * minmod(p0 - pu, p1 - p0)
            else:
                pd = val(ph, ni + di, nj + dj, xc, yc, p1)
                pf = p1 - 0.5 * minmod(pd - p1, p1 - p0)
        return uf, pf

    @ti.func
    def advect_relax(ph: ti.template(), out: ti.template()):
        xc, yc = st[S_XC], st[S_YC]
        dt = P[wc.P_DT]
        for j, i in tau:
            if solid(i, j, xc, yc):
                out[j, i] = 0.0
                tau[j, i] = tau0
            else:
                ue, fe = face(ph, i, j, 1, 0, xc, yc)
                uw, fw = face(ph, i, j, -1, 0, xc, yc)
                un, fn = face(ph, i, j, 0, 1, xc, yc)
                us, fs = face(ph, i, j, 0, -1, xc, yc)
                net = ue * fe - uw * fw + un * fn - us * fs
                div = ue - uw + un - us
                fv = ph[j, i] - (net - ph[j, i] * div)
                fv = ti.min(ti.max(fv, 0.0), 1.0)
                eta = eta_of(fv)
                g = gd[j, i] / dt
                s = eta * g
                if ti.static(npass > 0):
                    s = s_res[j, i]
                fhat = 0.0
                if s > 1e-12:
                    fhat = ti.cast(ti.exp(-ti.exp(ti.cast(P[wc.P_BETA] * ti.log(ti.cast(P[wc.P_SIG] / s, ti.f32)), ti.f32))), ti.f64)
                rate = g / P[wc.P_G0] + 1.0 / P[wc.P_TR]
                fv = fhat + (fv - fhat) * ti.cast(ti.exp(ti.cast(-rate * dt, ti.f32)), ti.f64)
                out[j, i] = fv
                tau[j, i] = 3.0 * eta_of(fv) * P[wc.P_NUCONV] + 0.5

    @ti.func
    def sigma_local(ph: ti.template()):
        xc, yc = st[S_XC], st[S_YC]
        for j, i in tau:
            s_a[j, i] = 0.0
            if not solid(i, j, xc, yc):
                s_a[j, i] = eta_of(ph[j, i]) * gd[j, i] / P[wc.P_DT]

    @ti.func
    def smooth_pass(src: ti.template(), dst: ti.template()):
        """One explicit diffusion pass (kappa = 0.2) inside the fluid, no flux through walls and the disc."""
        xc, yc = st[S_XC], st[S_YC]
        for j, i in tau:
            v = src[j, i]
            acc = 0.0
            if not solid(i, j, xc, yc):
                for d in ti.static(range(4)):
                    ni = i + ti.static([1, -1, 0, 0][d])
                    nj = j + ti.static([0, 0, 1, -1][d])
                    if valid(ni, nj, xc, yc):
                        acc += src[nj, ni] - v
            dst[j, i] = v + 0.2 * acc

    @ti.kernel
    def step(fa: ti.template(), fb: ti.template(), pa: ti.template(), pb: ti.template()):
        """One full time step in ONE kernel launch (the top-level loops of the inlined functions run in order)."""
        force_and_update(fa)
        particle_update()
        stream_collide(fa, fb)
        move(fb)
        finish_move()
        if ti.static(npass > 0):
            sigma_local(pa)
            for q in ti.static(range(npass)):
                if ti.static(q % 2 == 0):
                    smooth_pass(s_a, s_b)
                else:
                    smooth_pass(s_b, s_a)
        advect_relax(pa, pb)

    @ti.kernel
    def shift_f(src: ti.template(), dst: ti.template(), k: ti.i32):
        for q, j, i in src:
            if j >= k:
                dst[q, j, i] = src[q, j - k, i]
            else:
                dst[q, j, i] = WT[q]

    @ti.kernel
    def shift_2d(src: ti.template(), dst: ti.template(), k: ti.i32, fill: ti.f64):
        for j, i in src:
            if j >= k:
                dst[j, i] = src[j - k, i]
            else:
                dst[j, i] = fill

    @ti.kernel
    def shift_inplace(fld: ti.template(), k: ti.i32, fill: ti.f64):
        for i in range(nx):                      # parallel over columns, serial along the column
            for jj in range(ny):
                j = ny - 1 - jj
                if j >= k:
                    fld[j, i] = fld[j - k, i]
                else:
                    fld[j, i] = fill

    return dict(step=step, shift_inplace=shift_inplace, f_a=f_a, f_b=f_b, tau=tau, phi_a=phi_a, phi_b=phi_b, rho=rho, ux=ux, uy=uy, gd=gd, st=st,
                init=init, shift_f=shift_f, shift_2d=shift_2d, tau0=tau0)


def simulate(a, arch="vulkan"):
    ti.init(arch=getattr(ti, arch), default_fp=ti.f64, offline_cache=True)
    dx = cpu.R_CYL / a.nr
    dt = a.u_lat * dx / a.u_ref
    nx = int(round((1 if a.half else 2) * cpu.HALF_WIDTH / dx))
    ny = a.h_window * a.nr
    R = float(a.nr)
    p = wc.params_vector(cpu.ETA_S, a.phi, cpu.PHI_M, cpu.PHI_0, a.eta_max * cpu.ETA_S, cpu.SIG_STAR, cpu.BETA,
                         cpu.GAMMA0, cpu.T_R, dt, cpu.RHO, dx)
    if a.newtonian > 0:
        p[wc.P_ETA_S], p[wc.P_PHI], p[wc.P_SIG] = a.newtonian, 0.0, 1e30
    if a.eta_min > 0:
        eta0 = wc.viscosity(0.0, p)
        if a.eta_min * cpu.ETA_S > eta0:
            p[wc.P_ETA_S] *= a.eta_min * cpu.ETA_S / eta0
    nu_lat = lambda eta: eta / cpu.RHO * dt / dx ** 2
    eta_lo, eta_hi = float(wc.viscosity(0.0, p)), float(wc.viscosity(1.0, p))
    info = {"dx_m": dx, "dt_s": dt, "nx": nx, "ny": ny, "eta_f0": eta_lo, "eta_f1": eta_hi,
            "contrast": eta_hi / eta_lo, "tau_min": 3 * nu_lat(eta_lo) + 0.5, "tau_max": 3 * nu_lat(eta_hi) + 0.5,
            "cell_Re_at_u_ref": a.u_ref * dx * cpu.RHO / eta_lo, "backend": f"taichi-{arch}"}
    print(json.dumps(info), flush=True)
    area = np.pi * R ** 2 * (0.5 if a.half else 1.0)
    M = a.rho_b / cpu.RHO * area
    W = -(a.rho_b - cpu.RHO) / cpu.RHO * area * cpu.G * dt ** 2 / dx
    VM = a.cv * area
    npass = int(round(2.5 * (a.ell / dx) ** 2)) if a.ell > 0 else 0
    info["nonlocal_passes"] = npass
    k = build(nx, ny, R, a.lam, p, M, W, VM, sym=bool(a.half), npass=npass)
    k["init"]()
    st = k["st"]
    y_target = float(a.y_ball * a.nr)
    st.from_numpy(np.array([0.0 if a.half else nx / 2, y_target] + [0.0] * 14))
    fa, fb, pa, pb = k["f_a"], k["f_b"], k["phi_a"], k["phi_b"]
    n_steps = int(round(a.T / dt))
    rec_every = max(1, int(round(2e-4 / dt)))
    snap_times = list(np.linspace(0, a.T, 7)[1:])
    rec, snaps, shifts, status = [], [], 0, "ok"
    frame_times = list(np.linspace(0, a.T, FRAMES + 1)[1:]) if FRAMES else []
    frames = []
    t0 = time.time()
    n, blk = 0, 0
    while n < n_steps:
        for _ in range(min(rec_every, n_steps - n)):
            k["step"](fa, fb, pa, pb)
            fa, fb = fb, fa
            pa, pb = pb, pa
            n += 1
        s = st.to_numpy()
        yc, U = s[S_YC], s[S_U]
        ks = int(np.floor(y_target - yc))
        if ks >= 1:                                   # moving window: shift by ks rows
            k["shift_f"](fa, fb, ks)
            fa, fb = fb, fa
            k["shift_2d"](pa, pb, ks, 0.0)
            pa, pb = pb, pa
            for fld, v in ((k["rho"], 1.0), (k["ux"], 0.0), (k["uy"], 0.0), (k["tau"], k["tau0"])):
                k["shift_inplace"](fld, ks, v)
            s[S_YC] += ks
            s[S_YCNEW] += ks
            st.from_numpy(s)
            shifts += ks
            yc += ks
        t = n * dt
        heavy = blk % 25 == 0
        blk += 1
        if heavy or not np.isfinite(U):
            ux_n, uy_n = k["ux"].to_numpy(), k["uy"].to_numpy()
            umax = float(np.sqrt(np.nanmax(ux_n ** 2 + uy_n ** 2)))
            ph = pa.to_numpy()
            fmax, taumax = float(ph.max()), float(k["tau"].to_numpy().max())
            r_n = k["rho"].to_numpy()
            gmax = float(k["gd"].to_numpy().max() / dt)
            rmin, rmax = float(r_n.min()), float(r_n.max())
        rec.append((t, -(yc + shifts - y_target) * dx, -U * dx / dt, s[S_F0X] * dx ** 3 / dt ** 2 * cpu.RHO,
                    fmax, gmax, taumax, umax, rmin, rmax))
        if not np.isfinite(U) or not np.isfinite(umax) or umax > 0.4:
            status = "unstable"
            print(f"STOP t={t:.4f}: unstable (max |u| lattice = {umax})", flush=True)
            break
        if blk % 2500 == 1:
            print(f"t={t:.3f}s U={-U * dx / dt:+.4f} m/s fmax={fmax:.3f} tau_max={taumax:.2f} "
                  f"Ma={umax * np.sqrt(3):.3f} wall={time.time() - t0:.0f}s", flush=True)
        if snap_times and t >= snap_times[0]:
            snap_times.pop(0)
            snaps.append((t, pa.to_numpy(), np.hypot(k["ux"].to_numpy(), k["uy"].to_numpy()) * dx / dt, yc))
        if frame_times and t >= frame_times[0]:        # dense frames for animations (--frames N)
            frame_times.pop(0)
            j0 = int(yc - 3 * a.nr)
            ph = pa.to_numpy()
            frames.append((t, -(yc + shifts - y_target) * dx, -U * dx / dt,
                           ph[max(j0, 0):j0 + 10 * a.nr].astype(np.float16), yc - max(j0, 0)))
    wall = time.time() - t0
    arr = np.array(rec)
    res = {"args": vars(a), "info": info, "status": status, "steps": n, "wall_s": wall,
           "mlups": nx * ny * n / wall / 1e6, "wall_per_sim_s": wall / (n * dt),
           "columns": ["t", "depth_m", "U_down_mps", "lift_N_per_m", "f_max", "gdot_max", "tau_max",
                       "umax_lattice", "rho_min", "rho_max"],
           "series": arr.tolist()}
    res["summary"] = cpu.summarize(arr[:, 0], arr[:, 2], a.t_skip) if status == "ok" else {}
    if frames:
        n0 = min(len(fr[3]) for fr in frames)
        np.savez_compressed(HERE / f"frames_{cpu.tag_of(a)}_gpu.npz", t=[fr[0] for fr in frames],
                            depth=[fr[1] for fr in frames], U=[fr[2] for fr in frames],
                            f=np.array([fr[3][:n0] for fr in frames]), yc=[fr[4] for fr in frames],
                            nr=a.nr, half=bool(a.half), R=0.02,
                            t_series=arr[:, 0], U_series=arr[:, 2])
    return res, snaps


FRAMES = 0


def main():
    import sys
    argv = sys.argv[1:]
    arch = "vulkan"
    if "--arch" in argv:
        i = argv.index("--arch")
        arch = argv[i + 1]
        del argv[i:i + 2]
    if "--eta-s" in argv:                     # solvent viscosity (Pa s); default cpu.ETA_S = 1e-3 (added by the lead)
        i = argv.index("--eta-s")
        cpu.ETA_S = float(argv[i + 1])
        del argv[i:i + 2]
    if "--half-width" in argv:                # channel half-width (m); default cpu.HALF_WIDTH = 0.06 (added by the lead)
        i = argv.index("--half-width")
        cpu.HALF_WIDTH = float(argv[i + 1])
        del argv[i:i + 2]
    global FRAMES
    if "--frames" in argv:                    # save N evenly spaced frames of f for animations (added by the lead)
        i = argv.index("--frames")
        FRAMES = int(argv[i + 1])
        del argv[i:i + 2]
    a = cpu.get_args(argv)
    tag = cpu.tag_of(a) + "_gpu"
    res, snaps = simulate(a, arch)
    json.dump(cpu.compact(res), open(HERE / f"settle_{tag}.json", "w"))
    s = res["summary"]
    print(f"{tag}: status={res['status']} wall={res['wall_s']:.0f}s MLUPS={res['mlups']:.0f} "
          f"wall/sim-s={res['wall_per_sim_s']:.0f}", flush=True)
    if s:
        print(f"  U mean {s['u_mean']:.4f} m/s, rms {s['u_rms']:.4f}, p2p {s['u_peak_to_peak']:.4f}, "
              f"peak frequency {s['f_peak_hz']:.2f} Hz", flush=True)
    if not a.no_plot:
        cpu.plot(res, snaps, HERE / f"settle_{tag}.png")


if __name__ == "__main__":
    main()
