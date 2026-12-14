"""Settle a heavy disk ("intruder") under a constant weight through a dense 2D suspension of frictional disks.

Question: does the intruder velocity reach a steady value, or does it oscillate (as a ball settling in
cornstarch does, von Kann et al., PRE 87, 042301 (2013))? Do the oscillations need friction (mu > 0)?

Run:  uv run simulate_intruder.py --phi 0.76 --mu 1 --load 3 --rho 4 --steps 200000 --tag test
      uv run simulate_intruder.py --walls --ny 640 --phi 0.80 --mu 1 --load 10 --rho 1000 --tag w   (bottom wall)
      (uv run simulate_intruder.py -h lists all options)
Out:  runs/<tag>.json (time series and parameters), runs/<tag>_final.npz (final disk positions, contacts)
Next: plot_intruder.py

Model: see lbmdem.py (D2Q9 LBM, PSM coupling, critical-load DEM: repulsion + lubrication + Coulomb friction).
Geometry: box nx * ny lattice nodes, periodic in x and y. Bidisperse disks, radii a and 1.4 a, 50/50 by number.
          Area fraction phi of the small disks, in the box minus the intruder. Intruder radius R.
          --walls: no-slip walls at the bottom and top instead of vertical periodicity (stop-go near the bottom,
          von Kann Sec. V). No body force and no frame correction then: the suspension disks are neutrally
          buoyant, the intruder alone has the weight W, the bottom wall carries it in the end. The intruder starts
          --y0 diameters (centre) below the top wall. Extra records: gap between intruder and bottom wall,
          forces of the bottom wall (all / under the intruder / on the intruder), disks touching the wall, area
          fraction below the intruder, and whether a touching (h < 0) contact path joins intruder and bottom wall.
Units (lattice): a = 4 nodes, fluid density 1, tau = 1 (eta = 1/6), F_R = 1e-3 or 5e-3 (repulsion force, --fr).
    stress scale        sigma* = F_R / a
    time scale          t0 = eta a / F_R   (= 1 / gammadot_0, the onset strain rate) = 667 (133) LBM steps
    velocity scale      a / t0 = F_R / eta = 6e-3 (3e-2)
    particle Stokes nr  St0 = rho_p a F_R / eta^2 = 0.14 (0.72) at the onset rate (keep F_R a fixed when changing a); the strain rates near the
                        intruder are 0.01-0.1 of the onset rate, so the actual Stokes number is < 0.1
    load                S = W / (2 R) / sigma*  (weight per intruder diameter, in units of sigma*)
    intruder inertia    rho = intruder density / fluid density (only sets the mass; the weight is set by S)
Parameters as in Pradipto & Hayakawa (Phys. Rev. Fluids 6, 033301 (2021)) where possible, but in 2D:
    dx = 0.25 a, Debye length LAMBDA = 0.02 a, lubrication cutoff h_min = 0.01 a, mu = 1.
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import lbmdem  # noqa: E402

RATIO = 1.4           # large / small radius
TAU = 1.0
ETA = (TAU - 0.5) / 3
# in units of the small radius a (a = --a lattice nodes, default 4):
LAMBDA_A = 0.02       # Debye length
H_MIN_A = 0.01        # lubrication regularisation (--hmin)
H_C_A = 0.5           # lubrication correction applied below this gap (LBM resolves larger gaps)
KN_A = 2000.0         # contact stiffness k_n = KN_A * F_R / a (x --kn-mult): overlap ~ 0.03 a at 60 F_R
SHRINK_A = 0.2        # hydrodynamic radius = contact radius - SHRINK_A * a


def parse():
    p = argparse.ArgumentParser()
    p.add_argument("--phi", type=float, default=0.76)
    p.add_argument("--mu", type=float, default=1.0)
    p.add_argument("--load", type=float, default=3.0, help="S = W / (2R) / sigma*")
    p.add_argument("--rho", type=float, default=4.0, help="intruder density / fluid density")
    p.add_argument("--radius", type=float, default=8.0, help="intruder radius / a")
    p.add_argument("--a", type=float, default=4.0, help="small radius in lattice nodes (resolution)")
    p.add_argument("--nx", type=int, default=320, help="box width in nodes at a = 4 (scaled with a)")
    p.add_argument("--ny", type=int, default=480, help="box height in nodes at a = 4 (scaled with a)")
    p.add_argument("--hmin", type=float, default=H_MIN_A, help="lubrication regularisation gap / a")
    p.add_argument("--kn-mult", type=float, default=1.0, help="multiplies the contact stiffness")
    p.add_argument("--steps", type=int, default=100000)
    p.add_argument("--max-wall", type=float, default=2700.0, help="stop after this many seconds")
    p.add_argument("--nsub", type=int, default=3)
    p.add_argument("--fr", type=float, default=1e-3, help="repulsion force F_R, lattice units (sets t0)")
    p.add_argument("--v0", type=float, default=0.0, help="initial intruder velocity (downward > 0), lattice units")
    p.add_argument("--every", type=int, default=50, help="record every this many steps")
    p.add_argument("--seed", type=int, default=1)
    p.add_argument("--frame-every", type=int, default=0, help="save disk positions every this many steps (animations)")
    p.add_argument("--backend", default="gpu")
    p.add_argument("--frame", default="zero_momentum", choices=["zero_momentum", "suspension"],
                   help="zero_momentum: periodic sedimentation; suspension: the suspension is held at rest "
                        "on average (like a container), needed for a heavy intruder")
    p.add_argument("--walls", action="store_true", help="no-slip walls at bottom and top (x stays periodic)")
    p.add_argument("--y0", type=float, default=3.0, help="walls: intruder centre this many diameters below the top")
    p.add_argument("--shrink", type=float, default=SHRINK_A, help="hydrodynamic radius = r - shrink * a")
    p.add_argument("--lub-mult", type=float, default=1.0, help="multiplies the lubrication prefactor")
    p.add_argument("--rest-stop", type=int, default=0,
                   help="walls: stop when the intruder moved < 0.05 a in this many steps with gap < 3 a (0: off)")
    p.add_argument("--tag", required=True)
    return p.parse_args()


def phi_below(sim, dxs=1.0):
    """Area fraction of the suspension disks in the column below the intruder: |x - x_int| < R, between the
    intruder bottom and max(bottom wall, intruder bottom - 2 R). Sampled on a grid of spacing dxs (nodes).
    NaN when the gap is smaller than 2 dxs."""
    R = sim.r[0]
    yb = sim.y[0] - R
    ya = max(sim.y_lo, yb - 2 * R)
    if yb - ya < 2 * dxs:
        return np.nan
    gx = sim.x[0] + np.arange(-R + dxs / 2, R, dxs)
    gy = np.arange(ya + dxs / 2, yb, dxs)
    X, Y = np.meshgrid(gx, gy)
    pts = np.stack([np.mod(X.ravel(), sim.lx), Y.ravel()], 1)
    sel = np.abs(sim.y[1:] - (ya + yb) / 2) < (yb - ya) / 2 + 2 * sim.r[1:].max()
    cx, cy, cr = np.mod(sim.x[1:][sel], sim.lx), sim.y[1:][sel], sim.r[1:][sel]
    if len(cr) == 0:
        return 0.0
    tree = cKDTree(np.stack([cx, cy], 1), boxsize=[sim.lx, 1e9])
    dist, idx = tree.query(pts, k=min(3, len(cr)))
    dist, idx = np.atleast_2d(dist.T).T, np.atleast_2d(idx.T).T
    return float((dist < cr[idx]).any(axis=1).mean())


def bridge(sim):
    """Does a path of touching contacts (h < 0) join the intruder to the bottom wall? Returns (0/1, number of
    disks in the intruder's contact cluster)."""
    n = sim.n
    ii = np.repeat(np.arange(n), np.diff(sim.start))
    jj = sim.pj
    dx = sim.x[jj] - sim.x[ii]
    dx -= sim.lx * np.round(dx / sim.lx)
    dy = sim.y[jj] - sim.y[ii]
    touch = np.hypot(dx, dy) < sim.r[ii] + sim.r[jj]
    wall = np.nonzero(sim.y - sim.r < sim.y_lo)[0]
    a = np.concatenate([ii[touch], wall])
    b = np.concatenate([jj[touch], np.full(len(wall), n)])
    g = coo_matrix((np.ones(len(a)), (a, b)), shape=(n + 1, n + 1))
    _, lab = connected_components(g, directed=False)
    return float(lab[0] == lab[n]), float((lab[:n] == lab[0]).sum())


def main():
    args = parse()
    (HERE / "runs").mkdir(exist_ok=True)
    out = HERE / "runs" / f"{args.tag}.json"
    A = args.a
    nx, ny = int(round(args.nx * A / 4)), int(round(args.ny * A / 4))
    FR = args.fr
    KN = KN_A * FR / A * args.kn_mult
    LAMBDA, H_MIN, H_C, SHRINK = LAMBDA_A * A, args.hmin * A, H_C_A * A, args.shrink * A
    r_int = args.radius * A
    t0w = time.time()
    y_int = ny + lbmdem.Y_LO - args.y0 * 2 * r_int if args.walls else None
    x, y, r, ov = lbmdem.make_packing(float(nx), float(ny), A, RATIO, r_int, args.phi, args.seed,
                                      walls=args.walls, y_int=y_int)
    t_pack = time.time() - t0w
    weight = args.load * 2 * r_int * FR / A
    sim = lbmdem.Sim(nx, ny, x, y, r, 1.0, args.rho, weight, tau=TAU, shrink=SHRINK, a=A, fr=FR,
                     lam=LAMBDA, h_min=H_MIN, h_c=H_C, kn=KN, mu=args.mu, nsub=args.nsub, backend=args.backend,
                     frame="walls" if args.walls else args.frame, c_lub_mult=args.lub_mult)
    sim.vy[0] = -args.v0
    t0 = ETA * A / FR
    meta = dict(vars(args), nx_nodes=nx, ny_nodes=ny, ratio=RATIO, tau=TAU, eta=ETA, F_R=FR, lam=LAMBDA, h_min=H_MIN, h_c=H_C, kn=KN,
                shrink=SHRINK, n_disks=int(len(r) - 1), r_int=r_int, weight=weight, t0_steps=t0,
                v_scale=A / t0, mass_int=float(sim.m[0]), pack_overlap=float(ov), pack_wall_s=t_pack)
    keys = ["t", "y", "vy", "vx", "omega", "vy_disks", "u_fluid", "f_hydro", "f_contact_n", "f_contact_t",
            "f_rep", "f_lub", "z_int", "n_contact_ring", "n_near_ring", "n_contact_all", "n_near_all",
            "n_slide_ring", "fn_mean_ring", "max_overlap", "u_max_fluid", "drho_max"]
    wall_keys = ["gap", "f_wall_bot", "f_wall_strip", "n_wall_contact", "n_wall_contact_strip", "f_wall_int",
                 "f_wall_top", "max_overlap_wall", "phi_below", "bridge", "n_bridge_cluster"]
    if args.walls:
        keys += wall_keys
    rec = {k: [] for k in keys}

    def record():
        d = sim.diag
        vals = [sim.t, sim.yun[0], sim.vy[0], sim.vx[0], sim.om[0], float(sim.vy[1:].mean()), sim.u_fluid,
                float(sim.fh[0, 1]), d[0], d[1], d[2], d[3], d[4], d[5], d[6], d[7], d[8], d[9], d[10], d[11], sim.u_max, sim.drho_max]
        if args.walls:
            vals += [sim.y[0] - sim.r[0] - sim.y_lo, d[12], d[13], d[14], d[15], d[16], d[17], d[18],
                     phi_below(sim), *bridge(sim)]
        for k, v in zip(keys, vals):
            rec[k].append(float(v))

    def dump(wall):
        meta.update(steps_done=sim.t, wall_s=wall, steps_per_s=sim.t / max(wall, 1e-9),
                    mlups=sim.t * nx * ny / max(wall, 1e-9) / 1e6)
        out.write_text(json.dumps({"meta": meta, "series": rec}))

    print(f"[{args.tag}] N={len(r) - 1} disks, W={weight:.4g}, m_int={sim.m[0]:.4g}, t0={t0:.0f} steps", flush=True)
    frames = {"t": [], "x": [], "y": []}
    t_start = time.time()
    y_hist = []
    mass0 = float(sim.gpu.moments()[0].sum()) if args.backend == "gpu" else float(sim.f.sum())
    for k in range(args.steps):
        sim.step()
        if args.walls and args.rest_stop and sim.t % 1000 == 0:
            y_hist.append(sim.y[0])
            nw = args.rest_stop // 1000
            if (len(y_hist) > nw and abs(y_hist[-1] - y_hist[-1 - nw]) < 0.05 * A
                    and sim.y[0] - sim.r[0] - sim.y_lo < 3 * A):
                print(f"[{args.tag}] intruder at rest near the bottom: stop at t={sim.t}", flush=True)
                break
        if sim.t % args.every == 0:
            record()
        if args.frame_every and sim.t % args.frame_every == 0:
            frames["t"].append(sim.t); frames["x"].append(sim.x.astype(np.float32)); frames["y"].append(sim.y.astype(np.float32))
        if sim.t % 20000 == 0:
            wall = time.time() - t_start
            dump(wall)
            print(f"[{args.tag}] t={sim.t} ({sim.t / t0:.1f} t0) vy={sim.vy[0]:.3e} "
                  f"contacts_ring={sim.diag[5]:.0f}/{sim.diag[6]:.0f} z_int={sim.diag[4]:.0f} "
                  f"maxov={sim.diag[11]:.3f} {sim.t / wall:.0f} steps/s"
                  + (f" gap={(sim.y[0] - sim.r[0] - sim.y_lo) / A:.2f} a F_wall={sim.diag[12] / weight:.2f} W"
                     if args.walls else ""), flush=True)
            if not np.isfinite(sim.vy[0]):
                break
            if wall > args.max_wall:
                break
    wall = time.time() - t_start
    mass1 = float(sim.gpu.moments()[0].sum()) if args.backend == "gpu" else float(sim.f.sum())
    meta.update(fluid_mass_drift=mass1 / mass0 - 1)
    dump(wall)
    np.savez_compressed(HERE / "runs" / f"{args.tag}_final.npz", x=sim.x.astype(np.float32),
                        y=sim.y.astype(np.float32), r=sim.r.astype(np.float32), start=sim.start, pj=sim.pj,
                        lx=sim.lx, ly=sim.ly)
    if frames["t"]:
        np.savez_compressed(HERE / "runs" / f"{args.tag}_frames.npz", t=np.array(frames["t"]), x=np.array(frames["x"]),
                            y=np.array(frames["y"]), r=sim.r.astype(np.float32), lx=sim.lx, ly=sim.ly,
                            t0=t0, v_scale=A / t0, mu=args.mu, phi=args.phi, walls=args.walls,
                            y_lo=sim.y_lo, y_hi=sim.y_hi)
    print(f"[{args.tag}] done: {sim.t} steps in {wall:.0f} s ({sim.t / wall:.0f} steps/s)", flush=True)


if __name__ == "__main__":
    main()
