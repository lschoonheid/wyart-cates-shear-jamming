"""Newtonian settling: FEM vs FV for the same ball, container and fluid inertia, without the WC model.

Run:  uv run newtonian_settling_check.py
Out:  newtonian_settling_check.json and .png, next to this script

Purpose: separate the hydrodynamics and the ball coupling from the WC rheology. The fluid has the constant viscosity
eta = eta(f = 0) at phi = 0.46 (0.0403 Pa s, the low-f state of the WC runs), rho = 1600, mu = 20 g, start from rest, 1.5 s.
The terminal Reynolds number is a few hundred, as in the WC runs. Solvers: femsolver.py (production mesh 1/2/4 mm and the
fine mesh 0.7/1.4/3.5 mm) and ../2d-fv/ballsolver.py (h = 2.5 and 1.25 mm; imported read-only, its default parameters).
"""
import json
import sys
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "2d-fv"))
import ballsolver as fv  # noqa: E402

from femsolver import Params, Solver  # noqa: E402

ETA = 1e-3 * (1 - 0.46 / 0.546) ** -2
MU, T_END = 0.02, 1.5


def run_fem(h):
    p = Params(newtonian_eta=ETA, mu=MU, h_ball=h[0] * 1e-3, h_near=h[1] * 1e-3, h_far=h[2] * 1e-3)
    s = Solver(p)
    st = s.initial_state()
    t, U, t0 = [], [], time.time()
    while st.t < T_END - 1e-12:
        st, _ = s.step(st)
        t.append(st.t); U.append(st.U)
    return {"solver": "FEM", "h_mm": list(h), "elements": int(s.mesh.t.shape[1]), "t": t, "U": U, "wall_s": time.time() - t0}


def run_fv(h):
    p = fv.Params(newtonian_eta=ETA, mu=MU, h=h * 1e-3)
    s = fv.Solver(p)
    st = s.initial_state()
    t, U, t0 = [], [], time.time()
    while st.t < T_END - 1e-12:
        st, _ = s.step(st)
        t.append(st.t); U.append(st.U)
    return {"solver": "FV", "h_mm": h, "t": t, "U": U, "wall_s": time.time() - t0}


if __name__ == "__main__":
    res = [run_fv(2.5), run_fv(1.25), run_fem((1.0, 2.0, 4.0)), run_fem((0.7, 1.4, 3.5))]
    fig, ax = plt.subplots(figsize=(8, 4))
    summary = []
    for r in res:
        t, U = np.asarray(r["t"]), np.asarray(r["U"])
        m = t > T_END - 0.3
        r["U_end_mean"], r["U_end_p2p"] = float(U[m].mean()), float(U[m].max() - U[m].min())
        r["U_at_0.1s"] = float(np.interp(0.1, t, U))
        lab = f"{r['solver']} h = {r['h_mm']} mm"
        ax.plot(t, U, label=lab)
        print(f"{lab:28s}: U(0.1 s) = {r['U_at_0.1s']:.4f}, U (last 0.3 s) = {r['U_end_mean']:.4f} m/s "
              f"(p2p {r['U_end_p2p']:.4f}), {r['wall_s']:.0f} s", flush=True)
        summary.append({k: v for k, v in r.items() if k not in ("t", "U")})
    ax.set(xlabel="t (s)", ylabel="U (m/s)", title=f"Newtonian eta = {ETA:.4f} Pa s, mu = 20 g")
    ax.legend()
    fig.tight_layout()
    fig.savefig(HERE / "newtonian_settling_check.png", dpi=100)
    (HERE / "newtonian_settling_check.json").write_text(json.dumps(summary, indent=1) + "\n")
