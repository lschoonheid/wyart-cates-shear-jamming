"""Validate the LBM-PSM fluid coupling: one disk settling in pure fluid in a periodic square box.

Question: does the terminal velocity of a single settling disk match the Stokes drag of a periodic square
array of cylinders (Hasimoto 1959), and does it converge with the grid resolution?

Run:  uv run validate_single_disk.py
Out:  validate_single_disk.json, next to this script

Theory (Hasimoto, J. Fluid Mech. 5, 317 (1959); square array, area fraction c = pi R^2 / L^2):
    F = 4 pi eta U / (-1/2 ln c - 0.738 + c - 0.887 c^2 + 2.039 c^3)
U is the disk velocity relative to the mean fluid velocity. The box is periodic, so a uniform upward force
density balances the weight (zero total momentum), as in the main simulation.
Cases: hydrodynamic radius 8, 16, 32 lattice units at the same c (box L = 7.5 R); Reynolds number < 0.1.
Also reports the effective hydrodynamic radius R_eff that makes the Hasimoto drag match.
"""
import json
import sys
import time
from pathlib import Path

import numpy as np
from scipy.optimize import brentq

sys.path.insert(0, str(Path(__file__).resolve().parent))
import lbmdem  # noqa: E402

OUT = Path(__file__).resolve().parent / "validate_single_disk.json"
TAU = 1.0
ETA = (TAU - 0.5) / 3
RADII = [8.0, 16.0, 32.0]        # hydrodynamic radius in lattice units
BOX = 7.5                        # box side / R
RHO_DISK = 4.0
U_TARGET = 2e-3                  # rough terminal velocity, sets the weight


def hasimoto_k(c):
    """F / (eta U) for a square array of cylinders at area fraction c."""
    return 4 * np.pi / (-0.5 * np.log(c) - 0.738 + c - 0.887 * c**2 + 2.039 * c**3)


def run(rh):
    lbox = int(round(BOX * rh))
    c = np.pi * rh**2 / lbox**2
    weight = hasimoto_k(c) * ETA * U_TARGET
    sim = lbmdem.Sim(lbox, lbox, np.array([lbox / 2]), np.array([lbox / 2]), np.array([rh + 0.8]),
                     1.0, RHO_DISK, weight, tau=TAU, shrink=0.8, backend="gpu")
    t_visc = lbox**2 / (TAU - 0.5) * 3          # L^2 / nu
    n_steps = int(0.5 * t_visc) + 20000
    rec = []
    t0 = time.time()
    for k in range(n_steps):
        sim.step()
        if k % 200 == 0:
            rec.append((k, sim.vy[0], sim.u_fluid))
    wall = time.time() - t0
    rec = np.array(rec)
    tail = rec[rec[:, 0] > 0.8 * n_steps]
    u_rel = -(tail[:, 1] - tail[:, 2]).mean()
    k_sim = weight / (ETA * u_rel)
    r_eff = brentq(lambda r: hasimoto_k(np.pi * r**2 / lbox**2) - k_sim, 0.3 * rh, 2 * rh)
    re = u_rel * 2 * rh / (ETA / 1.0)
    print(f"R_h={rh:5.1f} L={lbox} c={c:.4f} U={u_rel:.3e} K_sim={k_sim:.3f} K_hasimoto={hasimoto_k(c):.3f} "
          f"ratio={k_sim / hasimoto_k(c):.3f} R_eff/R_h={r_eff / rh:.3f} Re={re:.3f} "
          f"steps={n_steps} wall={wall:.0f}s")
    return dict(r_h=rh, box=lbox, c=c, weight=weight, u_rel=u_rel, k_sim=k_sim, k_hasimoto=hasimoto_k(c),
                ratio=k_sim / hasimoto_k(c), r_eff=r_eff, reynolds=re, steps=n_steps, wall_s=wall,
                drift=float(tail[:, 1].std() / abs(tail[:, 1].mean())),
                t=rec[:, 0].tolist(), v=rec[:, 1].tolist(), u_fluid=rec[:, 2].tolist())


def main():
    out = {"tau": TAU, "eta": ETA, "cases": [run(rh) for rh in RADII]}
    OUT.write_text(json.dumps(out))
    print("wrote", OUT)


if __name__ == "__main__":
    main()
