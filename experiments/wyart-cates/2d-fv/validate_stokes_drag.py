"""Validate the solver: the Stokes drag on a sphere (axi) or a cylinder (planar) that moves along the axis of a container.

Run:  uv run validate_stokes_drag.py [h ...]          (cell sizes in mm, default 2.0 1.25)
Out:  validate_stokes_drag.json, next to this script

Newtonian fluid with a high viscosity (Re << 1), ball held at a constant speed U, run to a steady state.
References (drag at low Re, ball on the axis, R / Rc = lambda):
    axi:    F = 6 pi eta R U K,   K = (1 - 0.75857 l^5) / (1 - 2.1050 l + 2.0865 l^3 - 1.7068 l^5 + 0.72603 l^6)
            (Haberman & Sayre 1958, as quoted in Happel & Brenner, Low Reynolds number hydrodynamics)
    planar: F = 4 pi eta U / (ln(1/l) - 0.9157 + 1.7244 l^2 - 1.7302 l^4 + 2.4056 l^6 - 4.5913 l^8)   per unit length
            (Faxen; cylinder moving between two parallel walls, as quoted in Happel & Brenner)
"""
import json
import sys
import time
from pathlib import Path

import numpy as np

from ballsolver import Params, Solver

OUT = Path(__file__).resolve().parent / "validate_stokes_drag.json"
ETA, U = 10.0, 0.01                        # Pa s, m/s  ->  Re = rho U 2R / eta = 0.06


def reference(p):
    l = p.R / p.Rc
    if p.geometry == "axi":
        K = (1 - 0.75857 * l**5) / (1 - 2.1050 * l + 2.0865 * l**3 - 1.7068 * l**5 + 0.72603 * l**6)
        return 6 * np.pi * ETA * p.R * U * K
    return 4 * np.pi * ETA * U / (np.log(1 / l) - 0.9157 + 1.7244 * l**2 - 1.7302 * l**4 + 2.4056 * l**6 - 4.5913 * l**8)


def run(geometry, h):
    p = Params(geometry=geometry, h=h, newtonian_eta=ETA, dt_max=0.02, z_below=0.12, z_above=0.12)
    s = Solver(p)
    st = s.initial_state(U)
    F = []
    t0 = time.time()
    for k in range(60):
        st, d = s.step(st, forced_U=U)
        F.append(d["F"])
    ref = reference(p)
    return {"geometry": geometry, "h": h, "cells": [s.Nr, s.Nz], "F": F[-1], "F_ref": ref,
            "rel_error": F[-1] / ref - 1, "change_last_10_steps": abs(F[-1] / F[-11] - 1), "wall_s": time.time() - t0}


if __name__ == "__main__":
    hs = [float(a) * 1e-3 for a in sys.argv[1:]] or [2.0e-3, 1.25e-3]
    res = []
    for geometry in ("axi", "planar"):
        for h in hs:
            r = run(geometry, h)
            res.append(r)
            print(f"{geometry:6s} h = {h*1e3:.2f} mm, cells {r['cells']}: F = {r['F']:.5g}, reference {r['F_ref']:.5g}, "
                  f"error {100*r['rel_error']:+.1f} %, steady to {r['change_last_10_steps']:.1e}, {r['wall_s']:.0f} s")
    OUT.write_text(json.dumps(res, indent=1) + "\n")
    print("wrote", OUT)
