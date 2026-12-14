"""Animate the surrogate-LBM settling cylinder from frames_<tag>.npz (simulate_settling_cylinder_gpu.py --frames N).

Usage:  uv run animate_frames.py frames_<tag>.npz [--out ../../../docs/animations/lbm_<tag>.mp4] [--fps 25]

Colour: frictional fraction f (cylinder frame, the moving window follows it). Cyan contour: jammed, i.e. eta(f) at the viscosity cap (f above f_jam with
phi / phi_J(f) = 1 - cap^-1/2); there the suspension is effectively solid.
"""
import argparse
import re
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.animation import FFMpegWriter, FuncAnimation

PHI_M, PHI_0 = 0.457, 0.546
CAP = 1e5   # default viscosity cap / eta_s of simulate_settling_cylinder.py


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("frames")
    ap.add_argument("--out", default=None)
    ap.add_argument("--fps", type=int, default=25)
    a = ap.parse_args()
    path = Path(a.frames)
    d = np.load(path)
    t, depth, U, F, yc = d["t"], d["depth"], d["U"], d["f"].astype(np.float32), d["yc"]
    nr, R = int(d["nr"]), float(d["R"])
    ts, Us = d["t_series"], d["U_series"]
    phi = float(re.search(r"phi([0-9.]+?)_", path.name).group(1))
    ell = re.search(r"ell([0-9.]+)mm", path.name)
    phi_j = phi / (1 - CAP ** -0.5)                   # eta(f) reaches the cap here: effectively solid
    f_jam = (PHI_0 - phi_j) / (PHI_0 - PHI_M)
    cm = R * 100 / nr                                  # cm per lattice cell
    if bool(d["half"]):
        mirror = lambda g: np.concatenate([g[:, ::-1], g], axis=1)
    else:
        mirror = lambda g: g
    ny, nx = mirror(F[0]).shape
    ext0 = [-nx / 2 * cm, nx / 2 * cm]

    fig = plt.figure(figsize=(10, 5.6))
    gs = fig.add_gridspec(2, 2, width_ratios=[1.25, 1], hspace=0.45, wspace=0.25)
    ax = fig.add_subplot(gs[:, 0])
    ext = lambda k: ext0 + [-yc[k] * cm, (ny - yc[k]) * cm]
    im = ax.imshow(mirror(F[0]), origin="lower", cmap="magma", vmin=0, vmax=1, extent=ext(0), aspect="equal",
                   interpolation="bilinear")
    for xw in ext0:
        ax.axvline(xw, color="0.6", lw=3)
    ax.add_patch(plt.Circle((0, 0), R * 100, color="0.75", ec="k", lw=0.8, zorder=3))
    cont = [None]
    ax.set_xlabel("x (cm)")
    ax.set_ylabel("y - y_cylinder (cm)")
    cb = fig.colorbar(im, ax=ax, shrink=0.8, pad=0.02)
    cb.set_label("frictional fraction f")
    ax.text(0.02, 0.02, "cylinder frame (moving window)\ncyan: jammed (viscosity at cap)",
            transform=ax.transAxes, color="w", fontsize=7.5, va="bottom")
    title = ax.set_title("")

    axu = fig.add_subplot(gs[0, 1])
    axu.plot(ts, Us, color="tab:blue", lw=1)
    dot, = axu.plot([], [], "o", color="tab:red", ms=6)
    axu.set_xlabel("t (s)")
    axu.set_ylabel("cylinder speed U (m/s)")
    axu.set_xlim(0, ts[-1])
    axu.grid(alpha=0.3)
    axd = fig.add_subplot(gs[1, 1])
    depth = np.abs(depth)
    axd.plot(t, depth * 100, color="0.3", lw=1)
    dot2, = axd.plot([], [], "o", color="tab:red", ms=6)
    axd.set_xlabel("t (s)")
    axd.set_ylabel("depth fallen (cm)")
    axd.set_xlim(0, ts[-1])
    axd.invert_yaxis()
    axd.grid(alpha=0.3)
    fig.suptitle(f"Surrogate lattice Boltzmann (WC viscosity in the collision operator): planar cylinder, "
                 f"phi = {phi}, ell = {ell.group(1) if ell else 0} mm, R/dx = {nr}", fontsize=10)

    def update(k):
        g = mirror(F[k])
        im.set_data(g)
        im.set_extent(ext(k))
        if cont[0] is not None:
            cont[0].remove()
        e = ext(k)
        xs = np.linspace(e[0], e[1], g.shape[1])
        ys = np.linspace(e[2], e[3], g.shape[0])
        cont[0] = ax.contour(xs, ys, g, levels=[f_jam], colors="cyan", linewidths=1.3)
        ax.set_ylim(-3 * R * 100, 7 * R * 100)
        dot.set_data([t[k]], [U[k]])
        dot2.set_data([t[k]], [depth[k] * 100])
        title.set_text(f"t = {t[k]:.3f} s,  U = {U[k]:.3f} m/s")
        return im, dot, dot2, title

    out = Path(a.out) if a.out else Path(__file__).resolve().parents[3] / "docs" / "animations" / f"lbm_{path.stem[7:]}.mp4"
    out.parent.mkdir(parents=True, exist_ok=True)
    FuncAnimation(fig, update, frames=len(t), blit=False).save(out, writer=FFMpegWriter(fps=a.fps, bitrate=2500), dpi=110)
    print(f"wrote {out} ({len(t)} frames, {t[-1] - t[0]:.2f} s simulated)")


if __name__ == "__main__":
    main()
