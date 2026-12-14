"""Animate LBM-DEM intruder runs side by side: disks, touching (frictional if mu > 0) contacts in red, intruder speed.

Usage:  uv run animate_intruder.py TAG [TAG ...] [--out ../../../docs/animations/dem_<tags>.mp4] [--fps 25]
Needs runs/<TAG>.json and runs/<TAG>_frames.npz (simulate_intruder.py --frame-every N).

The view follows the intruder (periodic box re-centred on it every frame). Disk colour: downward speed (from two
consecutive frames) relative to the mean intruder speed; a bright region around the intruder is dragged along with it,
i.e. a jammed plug that moves as one body. Red lines join touching disks (gap h < 0):
in the critical-load model these contacts carry Coulomb friction when mu > 0, so a red network spanning the box
is a frictionally jammed region.
"""
import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.animation import FFMpegWriter, FuncAnimation
from matplotlib.collections import EllipseCollection, LineCollection
from scipy.spatial import cKDTree

HERE = Path(__file__).resolve().parent
RUNS = HERE / "runs"


def contacts(x, y, r, lx, ly):
    """Touching pairs (h < 0) in a periodic box: (i, j, dx, dy) with minimum-image offsets."""
    pts = np.stack([np.mod(x, lx), np.mod(y, ly)], axis=1)
    pairs = cKDTree(pts, boxsize=[lx, ly]).query_pairs(2 * r.max(), output_type="ndarray")
    i, j = pairs[:, 0], pairs[:, 1]
    dx = x[j] - x[i]
    dx -= lx * np.round(dx / lx)
    dy = y[j] - y[i]
    dy -= ly * np.round(dy / ly)
    touch = np.hypot(dx, dy) < r[i] + r[j]
    return i[touch], j[touch], dx[touch], dy[touch]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("tags", nargs="+")
    ap.add_argument("--out", default=None)
    ap.add_argument("--fps", type=int, default=25)
    a = ap.parse_args()
    runs = []
    for tag in a.tags:
        d = json.loads((RUNS / f"{tag}.json").read_text())
        m, s = d["meta"], {k: np.asarray(v) for k, v in d["series"].items()}
        fr = np.load(RUNS / f"{tag}_frames.npz")
        runs.append(dict(tag=tag, meta=m, t=s["t"] / m["t0_steps"], v=-(s["vy"] - s["u_fluid"]) / m["v_scale"],
                         ft=fr["t"] / m["t0_steps"], X=fr["x"], Y=fr["y"], r=fr["r"], lx=float(fr["lx"]), ly=float(fr["ly"])))
    nf = min(len(R["ft"]) for R in runs)
    n = len(runs)
    lx, ly = runs[0]["lx"], runs[0]["ly"]
    fig = plt.figure(figsize=(4.2 * n + 0.5, 8.6))
    gs = fig.add_gridspec(2, n, height_ratios=[ly / lx * 1.0, 0.55], hspace=0.25)
    axu = fig.add_subplot(gs[1, :])
    arts, boxes = [], []
    for k, R in enumerate(runs):
        ax = fig.add_subplot(gs[0, k])
        r = R["r"]
        ec = EllipseCollection(2 * r, 2 * r, np.zeros_like(r), units="xy", offsets=np.zeros((len(r), 2)),
                               offset_transform=ax.transData, cmap="viridis", edgecolors="none")
        ec.set_array(np.zeros(len(r)))
        ec.cmap.set_bad("0.3")
        ec.set_clim(0, 1.2)
        ax.add_collection(ec)
        R["umean"] = float(R["v"][len(R["v"]) // 4:].mean())   # mean intruder speed (after the start-up)
        lc = LineCollection([], colors="#d62728", linewidths=0.9, alpha=0.9)
        ax.add_collection(lc)
        ax.set_xlim(0, lx)
        ax.set_ylim(0, ly)
        ax.set_aspect("equal")
        ax.set_xticks([])
        ax.set_yticks([])
        mu = R["meta"]["mu"]
        ax.set_title(f"friction mu = {mu:g}" + ("  (red: frictional contacts)" if mu > 0 else "  (red: contacts, frictionless)"),
                     fontsize=9)
        line, = axu.plot(R["t"], R["v"], lw=0.8, label=f"mu = {mu:g}")
        dot, = axu.plot([], [], "o", color=line.get_color(), ms=6)
        txt = ax.text(0.02, 0.98, "", transform=ax.transAxes, va="top", fontsize=8,
                      bbox=dict(fc="w", alpha=0.8, lw=0))
        arts.append((ec, lc, dot, txt))
        boxes.append(ax)
    cb = fig.colorbar(arts[0][0], ax=boxes, shrink=0.7, pad=0.02)
    cb.set_label("disk speed downward / mean intruder speed")
    axu.set_xlabel("time  t / t0")
    axu.set_ylabel("intruder speed  U / (a/t0)")
    axu.set_xlim(0, max(R["ft"][nf - 1] for R in runs))
    axu.legend(fontsize=8, loc="upper right")
    axu.grid(alpha=0.3)
    m0 = runs[0]["meta"]
    fig.suptitle(f"LBM-DEM: {m0['n_disks']} disks, phi = {m0['phi']}, intruder (dark) radius {m0['radius']:g} a, "
                 f"density {m0['rho']:g} x fluid; view follows the intruder", fontsize=10)

    def update(f):
        out = []
        for R, (ec, lc, dot, txt) in zip(runs, arts):
            x, y, r = R["X"][f].astype(float), R["Y"][f].astype(float), R["r"].astype(float)
            sx, sy = lx / 2 - x[0], ly / 2 - y[0]            # re-centre on the intruder
            xs, ys = np.mod(x + sx, lx), np.mod(y + sy, ly)
            ec.set_offsets(np.stack([xs, ys], axis=1))
            f0 = max(f - 1, 0)
            dyy = y - R["Y"][f0].astype(float)
            dyy -= ly * np.round(dyy / ly)
            dtf = max(R["ft"][f] - R["ft"][f0], 1e-9)
            vdown = -dyy / dtf / R["umean"]
            vdown[0] = np.nan                                  # intruder drawn grey
            ec.set_array(vdown)
            i, j, dx, dy = contacts(xs, ys, r, lx, ly)
            seg = np.stack([np.stack([xs[i], ys[i]], 1), np.stack([xs[i] + dx, ys[i] + dy], 1)], axis=1)
            lc.set_segments(seg)
            t = R["ft"][f]
            q = min(np.searchsorted(R["t"], t), len(R["t"]) - 1)
            dot.set_data([R["t"][q]], [R["v"][q]])
            txt.set_text(f"t = {t:.0f} t0\nU = {R['v'][q]:.3f} a/t0\ncontacts: {len(i)}")
            out += [ec, lc, dot, txt]
        return out

    out = Path(a.out) if a.out else HERE.parents[2] / "docs" / "animations" / ("dem_" + "_vs_".join(a.tags) + ".mp4")
    out.parent.mkdir(parents=True, exist_ok=True)
    FuncAnimation(fig, update, frames=nf, blit=False).save(out, writer=FFMpegWriter(fps=a.fps, bitrate=3000), dpi=100)
    print(f"wrote {out} ({nf} frames)")


if __name__ == "__main__":
    main()
