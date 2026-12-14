"""Animate a settling run: the frictional fraction f around the ball (ball frame) and the ball speed.

Usage:  uv run animate_settling.py runs/<name>.json [--out ../../../docs/animations/<name>.mp4] [--fps 25]
Needs runs/<name>.npz with dense snapshots (simulate_settling.py --snapshots N, e.g. 300).

Colour: f (0 = frictionless contacts, 1 = all contacts frictional). Cyan contour: jammed, i.e. eta(f) at the viscosity cap (f above f_jam with
phi / phi_J(f) = 1 - cap^-1/2); there the suspension is effectively solid.
"""
import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.animation import FFMpegWriter, FuncAnimation, PillowWriter

from plot_settling import body_patches


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run")
    ap.add_argument("--out", default=None)
    ap.add_argument("--fps", type=int, default=25)
    ap.add_argument("--gif", action="store_true", help="also write a GIF next to the MP4")
    a = ap.parse_args()
    run = Path(a.run)
    d = json.load(open(run))
    p = d["params"]
    snap = np.load(run.with_suffix(".npz"))
    t, U = np.array(d["t"]), np.array(d["U"])
    ts, F = snap["t"], snap["f"]
    rc, zc, R = snap["rc"], snap["zc"], float(snap["R"])
    axi = p["geometry"] == "axi"
    phi_j = p["phi"] / (1 - p["eta_max_ratio"] ** -0.5)   # eta(f) reaches the cap here: effectively solid
    f_jam = (p["phi_0"] - phi_j) / (p["phi_0"] - p["phi_m"])
    depth = np.concatenate([[0], np.cumsum(0.5 * (U[1:] + U[:-1]) * np.diff(t))])

    # mirror r -> [-Rc, Rc] for display (axisymmetric axis / planar symmetry plane at r = 0)
    xs = np.concatenate([-rc[::-1], rc]) * 100
    zs = zc * 100
    mirror = lambda g: np.concatenate([g[::-1], g], axis=0).T   # (z, x)

    fig = plt.figure(figsize=(10, 5.6))
    gs = fig.add_gridspec(2, 2, width_ratios=[1.25, 1], hspace=0.45, wspace=0.25)
    ax = fig.add_subplot(gs[:, 0])
    im = ax.imshow(mirror(F[0]), origin="lower", cmap="magma", vmin=0, vmax=1, aspect="equal",
                   extent=[xs[0], xs[-1], zs[0], zs[-1]], interpolation="bilinear")
    for xw in (xs[0], xs[-1]):
        ax.axvline(xw, color="0.6", lw=3)                       # container wall
    [ax.add_patch(b) for b in body_patches(p, R, "0.75", ec="k", lw=0.8, zorder=3)]
    ax.set_ylim(zs[0], zs[-1])                          # the rod patch extends far beyond the domain
    cont = [ax.contour(xs, zs, mirror(F[0]), levels=[f_jam], colors="cyan", linewidths=1.3)]
    ax.set_xlabel("r (cm)" if axi else "x (cm)")
    ax.set_ylabel("z - z_ball (cm)")
    cb = fig.colorbar(im, ax=ax, shrink=0.8, pad=0.02)
    cb.set_label("frictional fraction f")
    ax.text(0.02, 0.02, "ball frame; fluid streams upward past the ball\ncyan: jammed (viscosity at cap)",
            transform=ax.transAxes, color="w", fontsize=7.5, va="bottom")
    title = ax.set_title("")
    bottom = p.get("bottom", 0.0)
    floor = None
    if bottom > 0:                                      # container bottom, rises towards the ball in the ball frame
        floor = plt.Rectangle((xs[0], zs[0] - 1), xs[-1] - xs[0], 1, color="0.55", zorder=4)
        ax.add_patch(floor)
        ax.set_ylim(zs[0], zs[-1])
        gap = np.array(d["gap"])

    axu = fig.add_subplot(gs[0, 1])
    axu.plot(t, U, color="tab:blue", lw=1)
    dot, = axu.plot([], [], "o", color="tab:red", ms=6)
    axu.set_xlabel("t (s)")
    axu.set_ylabel("ball speed U (m/s)")
    axu.set_xlim(0, t[-1])
    axu.grid(alpha=0.3)

    axd = fig.add_subplot(gs[1, 1])
    axd.plot(t, depth * 100, color="0.3", lw=1)
    dot2, = axd.plot([], [], "o", color="tab:red", ms=6)
    axd.set_xlabel("t (s)")
    axd.set_ylabel("depth fallen (cm)")
    if p.get("bottom", 0.0) > 0:
        axd.axhline((p["bottom"] - p["R"]) * 100, color="0.55", lw=2)
        axd.text(0.02, (p["bottom"] - p["R"]) * 100, " bottom", color="0.4", fontsize=8, va="bottom",
                 transform=axd.get_yaxis_transform())
    axd.set_xlim(0, t[-1])
    axd.invert_yaxis()
    axd.grid(alpha=0.3)
    shape = {"sphere": "sphere", "cylinder": f"flat cylinder (L = {p.get('L', 0) * 100:.0f} cm)", "rod": "long rod, flat tip",
             "capped_rod": "long rod, round tip"}[p.get("shape", "sphere")]
    geo = f"axisymmetric {shape}, R = {p['R'] * 100:g} cm" if axi else "planar cylinder"
    fig.suptitle(f"Finite volume, Wyart-Cates: {geo}, phi = {p['phi']}, ball mass {p['mu'] * 1000:.0f} g, "
                 f"container radius {p['Rc'] * 100:.0f} cm, ell = {p.get('ell', 0) * 1000:.0f} mm", fontsize=10)

    def update(k):
        im.set_data(mirror(F[k]))
        for c in cont[0].collections if hasattr(cont[0], "collections") else [cont[0]]:
            c.remove()
        cont[0] = ax.contour(xs, zs, mirror(F[k]), levels=[f_jam], colors="cyan", linewidths=1.3)
        i = min(np.searchsorted(t, ts[k]), len(t) - 1)
        dot.set_data([t[i]], [U[i]])
        dot2.set_data([t[i]], [depth[i] * 100])
        title.set_text(f"t = {ts[k]:.3f} s,  U = {U[i]:.3f} m/s")
        if floor is not None:
            zb = (-bottom + depth[i]) * 100
            floor.set_bounds(xs[0], zs[0] - 1, xs[-1] - xs[0], zb - zs[0] + 1)
            title.set_text(f"t = {ts[k]:.3f} s,  U = {U[i]:.3f} m/s,  gap {gap[min(i, len(gap) - 1)] * 100:.2f} cm")
        return im, dot, dot2, title

    out = Path(a.out) if a.out else Path(__file__).resolve().parents[3] / "docs" / "animations" / f"fv_{run.stem}.mp4"
    out.parent.mkdir(parents=True, exist_ok=True)
    anim = FuncAnimation(fig, update, frames=len(ts), blit=False)
    anim.save(out, writer=FFMpegWriter(fps=a.fps, bitrate=2500), dpi=110)
    if a.gif:
        anim.save(out.with_suffix(".gif"), writer=PillowWriter(fps=a.fps), dpi=70)
    print(f"wrote {out} ({len(ts)} frames, {ts[-1] - ts[0]:.2f} s simulated)")


if __name__ == "__main__":
    main()
