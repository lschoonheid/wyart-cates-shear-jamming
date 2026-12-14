"""Validate the finite-element solver: the Stokes drag on a sphere that moves along the axis of a cylinder.

Run:  uv run validate_stokes_drag.py
Out:  validate_stokes_drag.json, next to this script

Newtonian fluid with a high viscosity (eta = 10 Pa s, U = 0.01 m/s, so Re = rho U 2R / eta = 0.06), ball held at the constant
speed U (no ball equation), backward Euler with a large time step until the drag is steady.
Reference (low Re, sphere on the axis of a cylinder, lambda = R / Rc = 1/3):
    F = 6 pi eta R U K,   K = (1 - 0.75857 l^5) / (1 - 2.1050 l + 2.0865 l^3 - 1.7068 l^5 + 0.72603 l^6) = 2.697
    (Haberman & Sayre 1958, as quoted in Happel & Brenner; the same formula as ../2d-fv/validate_stokes_drag.py)
Cases: the mesh of the settling runs (1 / 2 / 4 mm), a fine mesh (0.6 / 1.2 / 3 mm), and the production mesh in a longer
domain (12 cm below and above), to check the effect of the finite length; also with the SUPG and backflow terms switched off.
"""
import json
import time
from pathlib import Path

import numpy as np

from femsolver import Params, Solver

OUT = Path(__file__).resolve().parent / "validate_stokes_drag.json"
ETA, U = 10.0, 0.01


def reference(p):
    l = p.R / p.Rc
    K = (1 - 0.75857 * l**5) / (1 - 2.1050 * l + 2.0865 * l**3 - 1.7068 * l**5 + 0.72603 * l**6)
    return 6 * np.pi * ETA * p.R * U * K


def run(label, **kw):
    p = Params(newtonian_eta=ETA, **kw)
    t0 = time.time()
    s = Solver(p)
    st = s.initial_state()
    F = []
    for _ in range(12):
        st, d = s.step(st, forced_U=U, dt=0.05)
        F.append(d["F"])
    ref = reference(p)
    r = {"case": label, "h_mm": [p.h_ball * 1e3, p.h_near * 1e3, p.h_far * 1e3], "z_below": p.z_below, "z_above": p.z_above,
         "supg": p.supg, "elements": int(s.mesh.t.shape[1]), "unknowns": int(s.n), "F": F[-1], "F_ref": ref,
         "rel_error": F[-1] / ref - 1, "change_last_step": abs(F[-1] / F[-2] - 1), "wall_s": time.time() - t0}
    print(f"{label:28s} {r['elements']:6d} elements: F = {r['F']:.6g} N, reference {ref:.6g} N, error {100*r['rel_error']:+.3f} %, "
          f"steady to {r['change_last_step']:.1e}, {r['wall_s']:.0f} s", flush=True)
    return r


if __name__ == "__main__":
    prod = dict(h_ball=1e-3, h_near=2e-3, h_far=4e-3)
    res = [run("production mesh", **prod),
           run("production mesh, no SUPG", supg=False, backflow=0.0, **prod),
           run("production mesh, long domain", z_below=0.12, z_above=0.12, **prod),
           run("fine mesh", h_ball=0.6e-3, h_near=1.2e-3, h_far=3e-3),
           run("coarse mesh", h_ball=2e-3, h_near=3e-3, h_far=5e-3)]
    OUT.write_text(json.dumps(res, indent=1) + "\n")
    print("wrote", OUT)
