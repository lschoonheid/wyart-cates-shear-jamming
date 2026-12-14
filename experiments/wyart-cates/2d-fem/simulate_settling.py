"""Simulate a ball that settles in a Wyart-Cates suspension with the finite-element solver (femsolver.py). Does its speed oscillate?

Run:  uv run simulate_settling.py --phi 0.460 --mu 0.02 --t-end 3 --name phi0.460_mu0.02
      (all options: uv run simulate_settling.py --help; mesh sizes in mm)
Out:  runs/<name>.json   time series (t, U, F, mean f near the ball, max eta), the parameters, the mesh size and the timing;
                         rewritten every 1000 steps, so a partial run can be plotted
      runs/<name>.npz    the mesh and snapshots of f on the P2 nodes at --snapshots times
Next: plot_settling.py runs/<name>.json, compare_fv.py

The ball starts at rest in a suspension at rest (f = 0). Model, frame and boundary conditions: see femsolver.py; they are the
same as in ../2d-fv/ballsolver.py (Richards et al. 2019 cornstarch fit; ball radius 2 cm in a container of radius 6 cm;
domain from 8 cm below to 12 cm above the ball). The json has the same keys as the FV runs (t, U, F, f_shell, eta_max).
"""
import argparse
import json
import time
from dataclasses import asdict
from pathlib import Path

import numpy as np

from femsolver import Params, Solver

HERE = Path(__file__).resolve().parent


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--phi", type=float, default=0.460)
    ap.add_argument("--mu", type=float, default=0.02, help="buoyancy-corrected mass [kg]")
    ap.add_argument("--t-end", type=float, default=3.0)
    ap.add_argument("--h-ball", type=float, default=1.0, help="element size on the ball [mm]")
    ap.add_argument("--h-near", type=float, default=2.0, help="element size near the ball and in its wake [mm]")
    ap.add_argument("--h-far", type=float, default=4.0, help="element size elsewhere [mm]")
    ap.add_argument("--dt-max", type=float, default=5e-4)
    ap.add_argument("--eta-max", type=float, default=1e5, help="cap of eta / eta_s")
    ap.add_argument("--eta-s", type=float, default=1e-3, help="solvent viscosity [Pa s]")
    ap.add_argument("--ell-mode", default="stress", choices=["stress", "fhat"])
    ap.add_argument("--ell", type=float, default=0.0, help="nonlocal length [mm] (0: local WC model)")
    ap.add_argument("--no-supg", action="store_true")
    ap.add_argument("--snapshots", type=int, default=40)
    ap.add_argument("--name", default="run")
    a = ap.parse_args()

    p = Params(phi=a.phi, mu=a.mu, h_ball=a.h_ball * 1e-3, h_near=a.h_near * 1e-3, h_far=a.h_far * 1e-3,
               dt_max=a.dt_max, supg=not a.no_supg, eta_max_ratio=a.eta_max, ell=a.ell * 1e-3, ell_mode=a.ell_mode, eta_s=a.eta_s)
    s = Solver(p)
    st = s.initial_state()
    out = HERE / "runs"
    out.mkdir(exist_ok=True)
    info = {"elements": int(s.mesh.t.shape[1]), "unknowns": int(s.n)}
    print(f"{a.name}: {info['elements']} elements, {info['unknowns']} unknowns", flush=True)
    snap_times = np.linspace(0, a.t_end, a.snapshots + 1)[1:]
    ts, Us, Fs, fsh, etamax = [], [], [], [], []
    snaps = {"t": [], "f": []}
    k, t0 = 0, time.time()

    def save():
        res = {"params": asdict(p), **info, "wall_s": time.time() - t0, "steps": k, "solver_stats": s.stats,
               "t": ts, "U": Us, "F": Fs, "f_shell": fsh, "eta_max": etamax}
        (out / f"{a.name}.json").write_text(json.dumps(res) + "\n")
        np.savez_compressed(out / f"{a.name}.npz", t=np.array(snaps["t"]), f=np.array(snaps["f"], dtype=np.float32),
                            p=s.mesh.p, tri=s.mesh.t, xs=s.xs, edofs=s.edofs, R=p.R)

    while st.t < a.t_end - 1e-12:
        st, dg = s.step(st)
        k += 1
        ts.append(st.t); Us.append(st.U); Fs.append(dg["F"])
        fsh.append(s.f_shell(st.f)); etamax.append(float(dg["eta_q"].max()))
        if len(snaps["t"]) < len(snap_times) and st.t >= snap_times[len(snaps["t"])] - 1e-12:
            snaps["t"].append(st.t); snaps["f"].append(st.f.copy())
        if k % 200 == 0:
            print(f"t = {st.t:.4f} s, U = {st.U:.4f} m/s, f(shell) = {fsh[-1]:.3f}, max eta = {etamax[-1]:.3g}, "
                  f"dt = {dg['dt']:.2e}, {(time.time()-t0)/st.t:.0f} s wall per s simulated", flush=True)
        if k % 1000 == 0:
            save()
        if not np.isfinite(st.U):
            print("diverged", flush=True)
            break
    save()
    print("wrote", out / f"{a.name}.json", flush=True)


if __name__ == "__main__":
    main()
