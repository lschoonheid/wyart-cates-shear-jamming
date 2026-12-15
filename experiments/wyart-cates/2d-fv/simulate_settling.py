"""Simulate a ball that settles in a Wyart-Cates suspension (finite volume, see ballsolver.py). Does its speed oscillate?

Run:  uv run simulate_settling.py --phi 0.455 --mu 0.02 --t-end 2 --h 1.25 --name run1
      (all options: uv run simulate_settling.py --help)
Out:  runs/<name>.json   time series (t, U, F, f near the ball, max eta) and the parameters
      runs/<name>.npz    snapshots of f and eta in the cells at --snapshots times
Next: plot_settling.py runs/<name>.json
Progress: a tqdm bar over the simulated time (on stderr; in a log file it refreshes once a minute), plus a log line
every 500 steps.

The ball starts at rest in a suspension at rest (f = 0). Parameters: see Params in ballsolver.py
(Richards et al. 2019 cornstarch fit; ball radius 2 cm in a container of radius 6 cm, as the 12 x 12 cm box of von Kann et al. 2013).
"""
import argparse
import json
import sys
import time
from dataclasses import asdict
from pathlib import Path

import numpy as np
from tqdm import tqdm

from ballsolver import Params, Solver

HERE = Path(__file__).resolve().parent


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--phi", type=float, default=0.455)
    ap.add_argument("--mu", type=float, default=0.02, help="buoyancy-corrected mass [kg] (planar: per metre)")
    ap.add_argument("--h", type=float, default=1.25, help="cell size [mm]")
    ap.add_argument("--t-end", type=float, default=2.0)
    ap.add_argument("--geometry", default="axi")
    ap.add_argument("--eta-max", type=float, default=1e5, help="cap of eta / eta_s")
    ap.add_argument("--t-r", type=float, default=0.24)
    ap.add_argument("--gamma0", type=float, default=0.1)
    ap.add_argument("--eta-s", type=float, default=1e-3)
    ap.add_argument("--ell", type=float, default=0.0, help="nonlocal length [mm] (0: local model)")
    ap.add_argument("--Rc", type=float, default=0.06, help="container radius [m]")
    ap.add_argument("--z-below", type=float, default=0.08, help="domain below the ball centre [m]")
    ap.add_argument("--z-above", type=float, default=0.12, help="domain above the ball centre [m]")
    ap.add_argument("--node-mean", default="arithmetic", help="viscosity on the nodes: arithmetic or harmonic")
    ap.add_argument("--ell-mode", default="stress", help="stress (default) or fhat (old variant)")
    ap.add_argument("--newtonian", type=float, default=0.0, help="> 0: Newtonian fluid with this viscosity [Pa s] (check)")
    ap.add_argument("--U0", type=float, default=0.0, help="initial speed of the ball [m/s]")
    ap.add_argument("--shape", default="sphere", help="sphere, cylinder, rod or capped_rod (see ballsolver.Params)")
    ap.add_argument("--R", type=float, default=0.02, help="body radius [m]")
    ap.add_argument("--L", type=float, default=0.04, help="length of the cylinder shape [m]")
    ap.add_argument("--bottom", type=float, default=0.0,
                    help="> 0: container bottom this far below the ball centre at t = 0 [m]; z-below is raised to fit it; "
                         "the run stops when the gap between ball and bottom is < 2 h")
    ap.add_argument("--dt-max", type=float, default=5e-4)
    ap.add_argument("--snapshots", type=int, default=40)
    ap.add_argument("--name", default="run")
    a = ap.parse_args()

    p = Params(phi=a.phi, mu=a.mu, h=a.h * 1e-3, geometry=a.geometry, eta_max_ratio=a.eta_max,
               t_r=a.t_r, gamma0=a.gamma0, eta_s=a.eta_s, dt_max=a.dt_max, ell=a.ell * 1e-3, Rc=a.Rc,
               z_below=a.z_below, z_above=a.z_above, node_mean=a.node_mean, ell_mode=a.ell_mode,
               newtonian_eta=a.newtonian, bottom=a.bottom, shape=a.shape, R=a.R, L=a.L)
    if a.bottom > 0:
        p.z_below = max(p.z_below, a.bottom + 2 * p.h)
    s = Solver(p)
    st = s.initial_state(a.U0)
    # cells in a shell around the ball (R < d < 1.5 R): the mean f there
    d = np.sqrt(s.rc[:, None] ** 2 + s.zc[None, :] ** 2)
    shell = (d > p.R) & (d < 1.5 * p.R)
    wts = np.broadcast_to(s.Vc, s.Nr * s.Nz).reshape(s.Nr, s.Nz) * shell
    snap_times = np.linspace(0, a.t_end, a.snapshots + 1)[1:]
    ts, Us, Fs, fsh, etamax, gaps = [], [], [], [], [], []
    snaps = {"t": [], "f": [], "eta": []}
    k, t0 = 0, time.time()
    out = HERE / "runs"
    out.mkdir(exist_ok=True)
    tty = sys.stderr.isatty()
    pbar = tqdm(total=a.t_end, desc=a.name, unit="s sim", mininterval=1 if tty else 60, dynamic_ncols=tty,
                bar_format="{desc}: {n:.3f}/{total:.2f} s simulated |{bar}| [{elapsed}<{remaining}]{postfix}")
    while st.t < a.t_end:
        st, dg = s.step(st)
        k += 1
        pbar.update(min(dg["dt"], a.t_end - pbar.n))
        if k % 50 == 0:
            pbar.set_postfix_str(f"U = {st.U:.4f} m/s" + (f", gap {gaps[-1] * 1e3:.1f} mm" if gaps else ""), refresh=False)
        ts.append(st.t); Us.append(st.U); Fs.append(dg["F"])
        fsh.append(float((st.f * wts).sum() / wts.sum())); etamax.append(float(dg["eta"].max()))
        if st.zb is not None:
            gaps.append(float(-p.R - st.zb))               # gap between the ball surface and the bottom
            if gaps[-1] < 2 * p.h:
                pbar.write(f"t = {st.t:.4f} s: gap {gaps[-1] * 1e3:.2f} mm < 2 h, stop")
                break
        if len(snaps["t"]) < len(snap_times) and st.t >= snap_times[len(snaps["t"])]:
            snaps["t"].append(st.t); snaps["f"].append(st.f.astype(np.float32)); snaps["eta"].append(dg["eta"].astype(np.float32))
        if k % 500 == 0:
            pbar.write(f"t = {st.t:.4f} s, U = {st.U:.4f} m/s, f(shell) = {fsh[-1]:.3f}, dt = {dg['dt']:.2e}, "
                       f"{(time.time()-t0)/st.t:.0f} s wall per s simulated")
        if k % 2000 == 0:                                  # partial save, so a long run is usable before it ends
            (out / f"{a.name}.json").write_text(json.dumps({"params": asdict(p), "cells": [s.Nr, s.Nz], "partial": True,
                "wall_s": time.time() - t0, "steps": k, "t": ts, "U": Us, "F": Fs, "f_shell": fsh, "eta_max": etamax, "gap": gaps}) + "\n")
            np.savez_compressed(out / f"{a.name}.npz", t=np.array(snaps["t"]), f=np.array(snaps["f"]),
                                eta=np.array(snaps["eta"]), rc=s.rc, zc=s.zc, R=p.R)
        if not np.isfinite(st.U):
            pbar.write("diverged"); break
    pbar.close()
    res = {"params": asdict(p), "cells": [s.Nr, s.Nz], "wall_s": time.time() - t0, "steps": k,
           "t": ts, "U": Us, "F": Fs, "f_shell": fsh, "eta_max": etamax, "gap": gaps}
    (out / f"{a.name}.json").write_text(json.dumps(res) + "\n")
    np.savez_compressed(out / f"{a.name}.npz", t=np.array(snaps["t"]), f=np.array(snaps["f"]), eta=np.array(snaps["eta"]),
                        rc=s.rc, zc=s.zc, R=p.R)
    print("wrote", out / f"{a.name}.json")


if __name__ == "__main__":
    main()
