"""GPU (Taichi, Vulkan) version of the fluid part of lbmdem.py: disk mapping, PSM collision + streaming, forces.

Not a script: imported by lbmdem.Sim when backend="gpu". Same model as the numba kernels in lbmdem.py.
Single precision; the populations are stored as deviations from the rest weights (f - w_i) to keep
small velocities and the small body force resolved. Only disk positions/velocities go to the GPU and only
forces come back each step, so the DEM can stay on the CPU.

walls=True: no-slip walls at y = -1/2 and ny - 1/2 (halfway bounce-back; x stays periodic); disk nodes behind
a wall are not mapped. A compile-time switch (ti.static), so the periodic kernel is unchanged.
"""
import numpy as np
import taichi as ti

_INIT = False


def init():
    global _INIT
    if not _INIT:
        ti.init(arch=ti.vulkan, default_fp=ti.f32, offline_cache=True, log_level=ti.WARN)
        _INIT = True


@ti.data_oriented
class FluidGPU:
    def __init__(self, nx, ny, n, tau, rh_small_max, rh_int, walls=False):
        init()
        self.walls = bool(walls)
        self.bs = 2 * int(np.ceil(rh_small_max)) + 4   # node box side for a small disk
        self.bi = 2 * int(np.ceil(rh_int)) + 4
        self.nx, self.ny, self.n, self.tau = nx, ny, n, tau
        self.f = ti.field(ti.f32, shape=(2, 9, ny, nx))  # two buffers
        self.src = 0
        self.sid = ti.field(ti.i32, shape=(2, ny, nx))
        self.seps = ti.field(ti.f32, shape=(2, ny, nx))
        self.cnt = ti.field(ti.i32, shape=(ny, nx))
        self.p = ti.field(ti.f32, shape=(n, 6))       # x, y, vx, vy, omega, r_h
        self.fh = ti.field(ti.f32, shape=(n + 2, 3))  # fx, fy, torque; last row: fluid area, fluid y momentum
        self.red = ti.field(ti.f32, shape=5)  # sum(1 - B), sum(1 - eps) * my, sum(1 - eps), max |u|, max |rho - 1|
        self.cx = ti.Vector([0, 1, 0, -1, 0, 1, -1, -1, 1])
        self.cy = ti.Vector([0, 0, 1, 0, -1, 1, 1, -1, -1])
        self.w = ti.Vector([4 / 9, 1 / 9, 1 / 9, 1 / 9, 1 / 9, 1 / 36, 1 / 36, 1 / 36, 1 / 36])
        self.opp = ti.Vector([0, 3, 4, 1, 2, 7, 8, 5, 6])
        self.f.fill(0.0)
        self._pbuf = np.zeros((n, 6), dtype=np.float32)
        self.u_max = 0.0
        self.drho_max = 0.0

    @ti.kernel
    def map_disks(self):
        for iy, ix in self.cnt:
            self.cnt[iy, ix] = 0
            self.sid[0, iy, ix] = -1
            self.sid[1, iy, ix] = -1
            self.seps[0, iy, ix] = 0.0
            self.seps[1, iy, ix] = 0.0
        for p, q in ti.ndrange(self.n, self.bs * self.bs):
            if p > 0:
                self._map_one(p, q, self.bs)
        for q in range(self.bi * self.bi):
            self._map_one(0, q, self.bi)

    @ti.func
    def _map_one(self, p, q, bs):
        x = self.p[p, 0]
        y = self.p[p, 1]
        r = self.p[p, 5]
        jx = int(ti.floor(x)) - bs // 2 + q % bs
        jy = int(ti.floor(y)) - bs // 2 + q // bs
        iy = (jy % self.ny + self.ny) % self.ny
        ix = (jx % self.nx + self.nx) % self.nx
        dx = jx - x
        dy = jy - y
        e = 0.5 - (ti.sqrt(dx * dx + dy * dy) - r)
        if ti.static(self.walls):
            if jy < 0 or jy >= self.ny:
                e = 0.0
        if e > 0.0:
            e = ti.min(e, 1.0)
            k = ti.atomic_add(self.cnt[iy, ix], 1)
            if k < 2:
                self.sid[k, iy, ix] = p
                self.seps[k, iy, ix] = e

    @ti.kernel
    def collide_stream(self, by: ti.f32, bx: ti.f32, src: ti.i32, do_max: ti.i32):
        tau = ti.static(self.tau)
        om = 1.0 / tau
        nx = self.nx
        ny = self.ny
        self.red[0] = 0.0
        self.red[1] = 0.0
        self.red[2] = 0.0
        self.red[3] = 0.0
        self.red[4] = 0.0
        for p in range(self.n):
            self.fh[p, 0] = 0.0
            self.fh[p, 1] = 0.0
            self.fh[p, 2] = 0.0
        for iy, ix in self.cnt:
            fl = ti.Vector([0.0] * 9)
            rho = 0.0
            mx = 0.0
            my = 0.0
            for i in ti.static(range(9)):
                fl[i] = self.f[src, i, iy, ix] + self.w[i]
                rho += fl[i]
                mx += fl[i] * self.cx[i]
                my += fl[i] * self.cy[i]
            ux = mx / rho
            uy = my / rho
            uyf = uy + tau * by / rho
            uxf = ux + tau * bx / rho
            usq = uxf * uxf + uyf * uyf
            out = ti.Vector([0.0] * 9)
            s0 = self.sid[0, iy, ix]
            et = self.seps[0, iy, ix] + self.seps[1, iy, ix]
            ec = ti.min(et, 1.0)
            ti.atomic_add(self.red[1], (1.0 - ec) * my)
            ti.atomic_add(self.red[2], 1.0 - ec)
            if do_max:   # only every 50th step: the global atomic max is slow
                ti.atomic_max(self.red[4], ti.abs(rho - 1.0))
                if ec < 0.5:
                    ti.atomic_max(self.red[3], ti.sqrt(ux * ux + uy * uy))
            if s0 < 0:
                ti.atomic_add(self.red[0], 1.0)
                for i in ti.static(range(9)):
                    cu = self.cx[i] * uxf + self.cy[i] * uyf
                    feq = self.w[i] * rho * (1.0 + 3.0 * cu + 4.5 * cu * cu - 1.5 * usq)
                    out[i] = fl[i] - om * (fl[i] - feq)
            else:
                bt = ec * (tau - 0.5) / ((1.0 - ec) + (tau - 0.5))
                ti.atomic_add(self.red[0], 1.0 - bt)
                usq0 = ux * ux + uy * uy
                fequ = ti.Vector([0.0] * 9)
                for i in ti.static(range(9)):
                    cu = self.cx[i] * uxf + self.cy[i] * uyf
                    feq = self.w[i] * rho * (1.0 + 3.0 * cu + 4.5 * cu * cu - 1.5 * usq)
                    out[i] = fl[i] - (1.0 - bt) * om * (fl[i] - feq)
                    cu0 = self.cx[i] * ux + self.cy[i] * uy
                    fequ[i] = self.w[i] * rho * (1.0 + 3.0 * cu0 + 4.5 * cu0 * cu0 - 1.5 * usq0)
                for k in ti.static(range(2)):
                    sk = self.sid[k, iy, ix]
                    if sk >= 0:
                        bk = bt * self.seps[k, iy, ix] / et
                        rx = ix - self.p[sk, 0]
                        rx -= nx * ti.floor(rx / nx + 0.5)
                        ry = iy - self.p[sk, 1]
                        ry -= ny * ti.floor(ry / ny + 0.5)
                        usx = self.p[sk, 2] - self.p[sk, 4] * ry
                        usy = self.p[sk, 3] + self.p[sk, 4] * rx
                        usqs = usx * usx + usy * usy
                        feqs = ti.Vector([0.0] * 9)
                        for i in ti.static(range(9)):
                            cu = self.cx[i] * usx + self.cy[i] * usy
                            feqs[i] = self.w[i] * rho * (1.0 + 3.0 * cu + 4.5 * cu * cu - 1.5 * usqs)
                        fx = 0.0
                        fy = 0.0
                        for i in ti.static(range(9)):
                            o = ti.static([0, 3, 4, 1, 2, 7, 8, 5, 6][i])
                            oms = fl[o] - fl[i] + feqs[i] - fequ[o]
                            out[i] += bk * oms
                            fx -= bk * oms * self.cx[i]
                            fy -= bk * oms * self.cy[i]
                        ti.atomic_add(self.fh[sk, 0], fx)
                        ti.atomic_add(self.fh[sk, 1], fy)
                        ti.atomic_add(self.fh[sk, 2], rx * fy - ry * fx)
            for i in ti.static(range(9)):
                jx = ix + self.cx[i]
                jy = iy + self.cy[i]
                if jx < 0:
                    jx += nx
                elif jx >= nx:
                    jx -= nx
                if ti.static(self.walls):
                    if jy < 0 or jy >= ny:   # halfway bounce-back: returns to this node, reversed
                        self.f[1 - src, ti.static([0, 3, 4, 1, 2, 7, 8, 5, 6][i]), iy, ix] = out[i] - self.w[i]
                    else:
                        self.f[1 - src, i, jy, jx] = out[i] - self.w[i]
                else:
                    if jy < 0:
                        jy += ny
                    elif jy >= ny:
                        jy -= ny
                    self.f[1 - src, i, jy, jx] = out[i] - self.w[i]

    @ti.kernel
    def pack_red(self):
        self.fh[self.n, 0] = self.red[0]
        self.fh[self.n, 1] = self.red[1] / self.red[2]
        self.fh[self.n + 1, 0] = self.red[3]
        self.fh[self.n + 1, 1] = self.red[4]

    def step(self, x, y, vx, vy, om, rh, by, bx=0.0):
        """One fluid step. Returns fh[n,2], th[n], sum over nodes of (1 - B) (the share of the body force that
        the fluid receives) and the mean fluid y velocity."""
        b = self._pbuf
        b[:, 0], b[:, 1], b[:, 2], b[:, 3], b[:, 4], b[:, 5] = x, y, vx, vy, om, rh
        self.p.from_numpy(b)
        self.map_disks()
        self.calls = getattr(self, "calls", 0) + 1
        do_max = self.calls % 50 == 0
        self.collide_stream(by, bx, self.src, int(do_max))
        self.src = 1 - self.src
        self.pack_red()
        fh = self.fh.to_numpy().astype(np.float64)
        if do_max:
            self.u_max, self.drho_max = fh[-1, 0], fh[-1, 1]   # Mach and compressibility check
        return fh[:-2, :2], fh[:-2, 2], fh[-2, 0], fh[-2, 1]


    def moments(self):
        """Density and velocity fields (ny, nx) of the current populations (for checks; slow, copies to host).
        Velocity = first moment / rho, without the half-force correction."""
        f = self.f.to_numpy()[self.src].astype(np.float64)
        w = np.array([4 / 9, 1 / 9, 1 / 9, 1 / 9, 1 / 9, 1 / 36, 1 / 36, 1 / 36, 1 / 36])
        f += w[:, None, None]
        cx = np.array([0, 1, 0, -1, 0, 1, -1, -1, 1])
        cy = np.array([0, 0, 1, 0, -1, 1, 1, -1, -1])
        rho = f.sum(0)
        return rho, np.tensordot(cx, f, 1) / rho, np.tensordot(cy, f, 1) / rho
