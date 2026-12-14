"""Validate the wall mode (walls at the bottom and top, x periodic) of lbmdem.py / lbm_gpu.py.

Question: are the no-slip walls in the right place and leak-free, is mass conserved, and does a disk settling
toward the bottom wall slow down as lubrication theory says, and come to rest on it without instability?

Run:  uv run validate_walls.py
Out:  validate_walls.json, next to this script

Checks
1. Poiseuille flow between the walls (body force b_x along x, no disks), GPU and CPU kernels:
   u(y) = b_x / (2 nu) (y - y_lo) (y_hi - y),  y_lo = -1/2, y_hi = ny - 1/2 (halfway bounce-back).
   Reports the max relative error of the profile and the drift of the total mass.
2. Closed box with a vertical body force b_y: no net flow through the walls (mean u_y -> 0), mass conserved.
3. One disk (radius R = 32 nodes, the intruder of simulate_intruder.py) pushed by a constant force W toward the
   bottom wall, Re < 1: (a) small W from 14 a above the wall (far field to h = 2 nodes), (b) larger W from 2 a
   (into the analytic lubrication range h < h_c = 2 nodes, down to the repulsion/contact). Drag coefficient
   K(h) = W / (eta U) against the contact gap h. 2D lubrication theory for a cylinder approaching a plane
   (Reynolds equation, both surfaces no-slip):  K_th = 3 sqrt(2) pi (R / h)^(3/2).
   What the model should give: the LBM resolves the flow around the hydrodynamic disk, i.e. the gap h + shrink
   with radius R - shrink, plus the analytic term C_LUB [(R/h)^(3/2) - (R/h_c)^(3/2)] for h < h_c:
       K_model = 3 sqrt(2) pi ((R - s) / (h + s))^(3/2) + C_LUB [...]
   Also: final rest gap/overlap, max fluid speed, mass drift.
"""
import json
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import lbmdem  # noqa: E402

OUT = HERE / "validate_walls.json"
TAU = 1.0
NU = (TAU - 0.5) / 3
ETA = NU


def poiseuille_gpu(ny=32, nx=4, bx=1e-6, steps=40000):
    from lbm_gpu import FluidGPU
    g = FluidGPU(nx, ny, 1, TAU, 1.0, 1.0, walls=True)
    p = np.array([[nx / 2], [ny / 2], [0.0], [0.0], [0.0], [-5.0]])   # r_h < 0: the disk maps no node
    m0 = g.moments()[0].sum()
    for _ in range(steps):
        g.step(*p, 0.0, bx)
    rho, ux, uy = g.moments()
    return profile_result(ny, bx, rho, ux, uy, m0)


def poiseuille_cpu(ny=32, nx=4, bx=1e-6, steps=40000):
    f = lbmdem.init_fluid(nx, ny)
    fn = np.empty_like(f)
    sid = -np.ones((2, ny, nx), dtype=np.int32)
    seps = np.zeros((2, ny, nx))
    fnode = np.zeros((2, ny, nx, 2))
    z = np.zeros(1)
    m0 = f.sum()
    for _ in range(steps):
        lbmdem.collide_stream(f, fn, sid, seps, z, z, z, z, z, TAU, 0.0, fnode, True, bx)
        f, fn = fn, f
    rho = f.sum(0)
    ux = np.tensordot(lbmdem.CX.astype(float), f, 1) / rho
    uy = np.tensordot(lbmdem.CY.astype(float), f, 1) / rho
    return profile_result(ny, bx, rho, ux, uy, m0)


def profile_result(ny, bx, rho, ux, uy, m0):
    y = np.arange(ny)
    y_lo, y_hi = lbmdem.Y_LO, ny + lbmdem.Y_LO
    u_th = bx / (2 * NU) * (y - y_lo) * (y_hi - y)
    u = ux.mean(1) + 0.5 * bx / rho.mean(1)          # half-force velocity
    err = float(np.abs(u - u_th).max() / u_th.max())
    return dict(max_rel_err=err, u_center=float(u[ny // 2]), u_center_theory=float(u_th[ny // 2]),
                mass_drift=float(rho.sum() / m0 - 1), max_abs_uy=float(np.abs(uy).max()))


def closed_box_gpu(ny=64, nx=16, by=1e-5, steps=20000):
    """Vertical body force in a closed box: the fluid must stay at rest (hydrostatic), no leak through walls."""
    from lbm_gpu import FluidGPU
    g = FluidGPU(nx, ny, 1, TAU, 1.0, 1.0, walls=True)
    p = np.array([[nx / 2], [ny / 2], [0.0], [0.0], [0.0], [-5.0]])
    m0 = g.moments()[0].sum()
    for _ in range(steps):
        g.step(*p, by, 0.0)
    rho, ux, uy = g.moments()
    uy_c = uy + 0.5 * by / rho
    return dict(mass_drift=float(rho.sum() / m0 - 1), mean_uy=float(uy_c.mean()), max_abs_u=float(
        np.hypot(ux, uy_c).max()), rho_bottom_minus_top=float(rho[0].mean() - rho[-1].mean()),
        rho_diff_hydrostatic=float(-by * (ny - 1) * 3))   # dp/dy = -b... p = rho/3 => drho = 3 b dy (sign: denser at the bottom for b < 0)


def disk_to_wall(R=32.0, nx=320, ny=256, weight=2e-3, gap0=56.0, a=4.0, fr=5e-3, steps=400000):
    shrink = 0.2 * a
    h_c, h_min = 0.5 * a, 0.01 * a
    x, y, r = np.array([nx / 2]), np.array([lbmdem.Y_LO + R + gap0]), np.array([R])
    sim = lbmdem.Sim(nx, ny, x, y, r, 1.0, 1.0, weight, tau=TAU, shrink=shrink, a=a, fr=fr, lam=0.02 * a,
                     h_min=h_min, h_c=h_c, kn=2000 * fr / a, mu=1.0, nsub=3, backend="gpu", frame="walls")
    m0 = sim.gpu.moments()[0].sum()
    rec = []
    t0 = time.time()
    for k in range(steps):
        sim.step()
        if k % 100 == 0:
            rec.append((k, sim.y[0] - R - sim.y_lo, sim.vy[0], sim.diag[16], sim.u_max))
        if k > 20000 and k % 5000 == 0 and abs(sim.vy[0]) < 1e-7:
            break
    wall = time.time() - t0
    rho = sim.gpu.moments()[0]
    rec = np.array(rec)
    h, v = rec[:, 1], -rec[:, 2]
    K = weight / (ETA * np.maximum(v, 1e-12))
    # quasi-steady part (skip the start-up)
    sel = (rec[:, 0] > 3000) & (v > 0)
    hs, Ks = h[sel], K[sel]
    rows = []
    for hq in [24.0, 16.0, 8.0, 4.0, 2.0, 1.0, 0.5, 0.25, 0.1]:
        j = np.argmin(np.abs(hs - hq))
        if abs(hs[j] - hq) < 0.2 * hq and j > 20:
            hj = hs[j]
            k_th = 3 * np.sqrt(2) * np.pi * (R / hj) ** 1.5
            k_model = 3 * np.sqrt(2) * np.pi * ((R - shrink) / (hj + shrink)) ** 1.5   # resolved gap
            if hj < h_c:
                k_model += lbmdem.C_LUB * ((R / max(hj, h_min)) ** 1.5 - (R / h_c) ** 1.5)
            rows.append(dict(h=float(hj), h_over_a=float(hj / a), K=float(Ks[j]), K_theory=float(k_th),
                             ratio=float(Ks[j] / k_th), K_model=float(k_model)))
    return dict(R=R, nx=nx, ny=ny, weight=weight, steps=int(rec[-1, 0]), wall_s=wall,
                h_final=float(h[-1]), h_final_over_a=float(h[-1] / a), v_final=float(v[-1]),
                max_u_fluid=float(rec[:, 4].max()), reynolds_max=float(v.max() * 2 * R / NU),
                mass_drift=float(rho.sum() / m0 - 1), table=rows,
                series=dict(t=rec[:, 0].tolist(), h=h.tolist(), v=v.tolist(), f_wall=rec[:, 3].tolist()))


def main():
    out = {}
    if "--disk-only" in sys.argv:          # skip the fluid-only checks
        out = json.loads(OUT.read_text())
        for k in [k for k in out if k.startswith("disk")]:
            del out[k]
    if "--disk-only" not in sys.argv:
        fluid_checks(out)
    disk_checks(out)
    OUT.write_text(json.dumps(out))
    print("wrote", OUT)


def fluid_checks(out):
    out["poiseuille_gpu"] = poiseuille_gpu()
    print("Poiseuille GPU:", out["poiseuille_gpu"], flush=True)
    out["poiseuille_cpu"] = poiseuille_cpu()
    print("Poiseuille CPU:", out["poiseuille_cpu"], flush=True)
    out["closed_box_gpu"] = closed_box_gpu()
    print("closed box GPU:", out["closed_box_gpu"], flush=True)


def disk_checks(out):
    for name, kw in [("disk_to_wall_far", dict(weight=2e-3, gap0=56.0, steps=300000)),
                     ("disk_to_wall_near", dict(weight=4e-2, gap0=8.0, steps=150000))]:
        d = disk_to_wall(**kw)
        out[name] = d
        print(f"{name}: W = {d['weight']}, {d['steps']} steps, {d['wall_s']:.0f} s, final gap {d['h_final']:.3f} "
              f"nodes, v_final {d['v_final']:.2e}, Re_max {d['reynolds_max']:.3f}, mass drift {d['mass_drift']:.2e}")
        for row in d["table"]:
            print("  h = {h:7.3f} ({h_over_a:6.3f} a)  K = {K:9.1f}  K_theory = {K_theory:9.1f}  ratio = {ratio:6.3f}"
                  "  K_model = {K_model:9.1f}".format(**row), flush=True)


if __name__ == "__main__":
    main()
