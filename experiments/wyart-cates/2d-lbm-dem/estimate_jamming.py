"""Estimate the jamming area fraction of the bidisperse disks without (mu = 0) and with (mu = 1) friction.

Question: between which area fractions is the suspension "DST-like" (frictional jamming phi_m < phi < phi_0,
the frictionless jamming)? The intruder runs need phi just above phi_m (lead's continuum result).

Run:  uv run estimate_jamming.py
Out:  estimate_jamming.json, next to this script

Method: DEM only (no fluid, no repulsion, no lubrication). Start from a random packing at phi = 0.70 in a
periodic box. Grow all radii in steps of d(phi) (0.004, then 0.001 once a pressure appears), and after each
step relax with a background drag -xi v until the disks stop (at most 6000 steps).
The contact pressure P = sum F_n d / (2 A). phi_J = the first area fraction where P stays above 1e-5 k_n
after relaxation. Three seeds per friction coefficient.
Protocol-dependent: isotropic compression of frictional disks depends on the compression history; take the
mu = 1 value as an estimate of the frictional jamming fraction phi_m, +-0.01.
"""
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import lbmdem  # noqa: E402

OUT = HERE / "estimate_jamming.json"
A, RATIO = 4.0, 1.4
L = 200.0
KN = 0.5
P_THRESH = 1e-5 * KN


def compress(mu, dphi, seed):
    x, y, r0, _ = lbmdem.make_packing(L, L, A, RATIO, A, 0.70, seed)  # disk 0 is a small disk here
    r = r0.copy()
    n = len(r)
    m = np.pi * r0**2
    inertia = 0.5 * m * r0**2
    vx, vy, om, yun = np.zeros(n), np.zeros(n), np.zeros(n), y.copy()
    start = np.zeros(n + 1, dtype=np.int64)
    pj = np.zeros(0, dtype=np.int64)
    tx, ty = np.zeros(0), np.zeros(0)
    diag = np.zeros(19)
    wt = np.zeros((len(r0), 2, 2))  # disk-wall springs (no walls here)
    xi = 2.0
    fh = np.zeros((n, 2))
    th = np.zeros(n)
    ext = np.zeros(n)
    phi = np.pi * (r**2).sum() / L**2
    curve = []
    while phi < 0.87:
        step_phi = dphi if (not curve or curve[-1][1] < 1e-7 * KN) else dphi / 4
        phi_new = phi + step_phi
        r *= np.sqrt(phi_new / phi)
        phi = phi_new
        for k in range(6000):
            fh[:, 0] = -xi * vx
            fh[:, 1] = -xi * vy
            th[:] = -xi * om * r**2
            if k % 10 == 0:
                start, pj, tx, ty = lbmdem.build_pairs(x, y, r, L, L, 0.5, start, pj, tx, ty)
            lbmdem.dem_substeps(x, y, vx, vy, om, yun, r, m, inertia, fh, th, ext, start, pj, tx, ty, L, L,
                                1, 1.0, A, 1e-12, 1e-3, 0.0, 1e-3, 1e-3, KN, 0.5 * KN, 0.2, mu, diag,
                                False, 0.0, 0.0, wt, lbmdem.C_LUB)
            if k > 200 and k % 100 == 0 and np.abs(vx).max() < 1e-7 and np.abs(vy).max() < 1e-7:
                break
        p = pressure(x, y, r, start, pj)
        curve.append((phi, p))
        if p > P_THRESH:
            return phi, curve
    return np.nan, curve


def pressure(x, y, r, start, pj):
    n = len(r)
    ii = np.repeat(np.arange(n), np.diff(start))
    dx = x[pj] - x[ii]
    dx -= L * np.round(dx / L)
    dy = y[pj] - y[ii]
    dy -= L * np.round(dy / L)
    d = np.hypot(dx, dy)
    ov = np.clip(r[ii] + r[pj] - d, 0, None)
    return float((KN * ov * d).sum() / (2 * L * L))


def main():
    res = []
    for mu in [0.0, 1.0]:
        for seed in [1, 2, 3]:
            phij, curve = compress(mu, 0.004, seed)
            print(f"mu={mu} seed={seed}: phi_J = {phij:.4f}", flush=True)
            res.append(dict(mu=mu, seed=seed, phi_j=phij, curve=curve))
    summary = {}
    for mu in [0.0, 1.0]:
        v = [q["phi_j"] for q in res if q["mu"] == mu]
        summary[f"mu={mu}"] = (float(np.mean(v)), float(np.std(v)))
        print(f"mu={mu}: phi_J = {np.mean(v):.4f} +- {np.std(v):.4f}")
    OUT.write_text(json.dumps({"runs": res, "summary": summary}))
    print("wrote", OUT)


if __name__ == "__main__":
    main()
