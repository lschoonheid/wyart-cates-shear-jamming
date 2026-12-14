"""Animate wall-mode LBM-DEM runs (simulate_intruder.py --walls) side by side: the intruder settling to the bottom.

Usage:  uv run animate_stopgo.py TAG [TAG ...] [--out ../../../docs/animations/dem_stopgo_<tags>.mp4] [--fps 25]
        [--from-gap G]  (start the movie when the intruder gap is below G intruder diameters; default: whole run)
Needs runs/<TAG>.json and runs/<TAG>_frames.npz (simulate_intruder.py --walls --frame-every N).

Fixed lab view of the whole box (no re-centring), bottom and top walls drawn as grey bars.
Disk colour: downward speed (from two consecutive frames) relative to the mean intruder speed in the bulk
(gap > 2 intruder diameters); the intruder is dark grey. Red lines join touching disks (gap h < 0; frictional
when mu > 0), and touching disks to the wall. Below: intruder speed (solid), gap to the bottom wall (dashed) and
the DEM force of the bottom wall on the disks under the intruder (|x - x_int| < 2R), in units of the weight W.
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


def contacts(x, y, r, lx, y_lo):
    """Touching pairs (h < 0), periodic in x only: (i, j, dx, dy) with minimum-image x offsets."""
    pts = np.stack([np.mod(x, lx), y - y_lo + 1.0], axis=1)
    pairs = cKDTree(pts, boxsize=[lx, 1e7]).query_pairs(2 * r.max(), output_type="ndarray")
    i, j = pairs[:, 0], pairs[:, 1]
    dx = x[j] - x[i]
    dx -= lx * np.round(dx / lx)
    dy = y[j] - y[i]
    touch = np.hypot(dx, dy) < r[i] + r[j]
    return i[touch], j[touch], dx[touch], dy[touch]


def load(tag):
    d = json.loads((RUNS / f"{tag}.json").read_text())
    m, s = d["meta"], {k: np.asarray(v, dtype=float) for k, v in d["series"].items()}
    fr = np.load(RUNS / f"{tag}_frames.npz")
    a = m["a"]
    D = 2 * m["r_int"]
    U = -s["vy"] / m["v_scale"]
    gapD = s["gap"] / D
    bulk = gapD > 2
    return dict(tag=tag, meta=m, t=s["t"] / m["t0_steps"], v=U, gap=s["gap"] / a, gapD=gapD,
                fw=s["f_wall_strip"] / m["weight"],
                umean=float(U[bulk][len(U[bulk]) // 5:].mean()) if bulk.sum() > 10 else float(np.abs(U).mean()),
                ft=fr["t"] / m["t0_steps"], X=fr["x"], Y=fr["y"], r=fr["r"], lx=float(fr["lx"]),
                y_lo=float(fr["y_lo"]), y_hi=float(fr["y_hi"]), a=a)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("tags", nargs="+")
    ap.add_argument("--out", default=None)
    ap.add_argument("--fps", type=int, default=25)
    ap.add_argument("--from-gap", type=float, default=None, help="start when gap < this many diameters")
    ap.add_argument("--stride", type=int, default=1, help="use every n-th frame")
    o = ap.parse_args()
    runs = [load(t) for t in o.tags]
    for R in runs:   # first frame index per run
        f0 = 0
        if o.from_gap is not None:
            yb = R["Y"][:, 0] - R["r"][0] - R["y_lo"]
            idx = np.nonzero(yb / (2 * R["r"][0]) < o.from_gap)[0]
            f0 = int(idx[0]) if len(idx) else 0
        R["f0"] = f0
    nf = min((len(R["ft"]) - R["f0"]) // o.stride for R in runs)
    n = len(runs)
    lx, ly = runs[0]["lx"], runs[0]["y_hi"] - runs[0]["y_lo"]
    a = runs[0]["a"]
    fig = plt.figure(figsize=(max(3.4 * n + 1.6, 7.5), 3.4 * ly / lx * 0.92 + 4.2))
    gs = fig.add_gridspec(3, n, height_ratios=[ly / lx * 0.92, 0.6, 0.45], hspace=0.22)
    axu = fig.add_subplot(gs[1, :])
    axg = axu.twinx()
    axf = fig.add_subplot(gs[2, :], sharex=axu)
    arts, boxes = [], []
    for k, R in enumerate(runs):
        ax = fig.add_subplot(gs[0, k])
        r = R["r"]
        ec = EllipseCollection(2 * r / a, 2 * r / a, np.zeros_like(r), units="xy", offsets=np.zeros((len(r), 2)),
                               offset_transform=ax.transData, cmap="viridis", edgecolors="none")
        ec.set_array(np.zeros(len(r)))
        ec.cmap.set_bad("0.25")
        ec.set_clim(0, 1.2)
        ax.add_collection(ec)
        lc = LineCollection([], colors="#d62728", linewidths=0.7, alpha=0.9)
        ax.add_collection(lc)
        wall_h = 1.0
        for yw in (R["y_lo"] / a - wall_h, R["y_hi"] / a):
            ax.add_patch(plt.Rectangle((0, yw), lx / a, wall_h, color="0.45", zorder=3))
        ax.set_xlim(0, lx / a)
        ax.set_ylim(R["y_lo"] / a - wall_h, R["y_hi"] / a + wall_h)
        ax.set_aspect("equal")
        ax.tick_params(labelsize=7)
        ax.set_xlabel("x / a", fontsize=8)
        if k == 0:
            ax.set_ylabel("y / a", fontsize=8)
        m = R["meta"]
        ax.set_title(f"mu = {m['mu']:g}, S = {m['load']:g}, rho = {m['rho']:g}", fontsize=9)
        line, = axu.plot(R["t"], R["v"], lw=0.8, label=f"U, {R['tag']}")
        axg.plot(R["t"], R["gap"], lw=1.0, ls="--", color=line.get_color(), alpha=0.7)
        dot, = axu.plot([], [], "o", color=line.get_color(), ms=5)
        axf.plot(R["t"], R["fw"], lw=0.7, color=line.get_color())
        txt = ax.text(0.03, 0.985, "", transform=ax.transAxes, va="top", fontsize=7,
                      bbox=dict(fc="w", alpha=0.85, lw=0), zorder=5)
        arts.append((ec, lc, dot, txt))
        boxes.append(ax)
    cb = fig.colorbar(arts[0][0], ax=boxes, shrink=0.6, pad=0.02)
    cb.set_label("disk speed downward / mean bulk intruder speed", fontsize=8)
    axf.set_xlabel("time  t / t0")
    axf.set_ylabel("F_wall / W", fontsize=8)
    axf.set_ylim(-0.5, min(8.0, max(float(np.nanmax(R["fw"])) for R in runs) * 1.05))   # impact spikes clipped
    axf.grid(alpha=0.3)
    plt.setp(axu.get_xticklabels(), visible=False)
    axu.set_ylabel("U / (a/t0)  (solid)", fontsize=8)
    axg.set_ylabel("gap / a  (dashed)", fontsize=8)
    t_lo = min(R["ft"][R["f0"]] for R in runs)
    t_hi = max(R["ft"][R["f0"] + (nf - 1) * o.stride] for R in runs)
    axu.set_xlim(t_lo, t_hi)
    axu.axhline(0, color="k", lw=0.5)
    axu.legend(fontsize=7, loc="upper right")
    axu.grid(alpha=0.3)
    axg.set_ylim(bottom=0)
    m0 = runs[0]["meta"]
    fig.suptitle(f"LBM-DEM with bottom/top walls: {m0['n_disks']} disks, phi = {m0['phi']}, intruder (dark) "
                 f"radius {m0['radius']:g} a; red: touching contacts", fontsize=9)

    def update(fi):
        out = []
        for R, (ec, lc, dot, txt) in zip(runs, arts):
            f = R["f0"] + fi * o.stride
            x, y, r = R["X"][f].astype(float), R["Y"][f].astype(float), R["r"].astype(float)
            ec.set_offsets(np.stack([x, y], axis=1) / a)
            fp = max(f - 1, 0)
            dtf = max(R["ft"][f] - R["ft"][fp], 1e-9)
            vdown = -(y - R["Y"][fp].astype(float)) / a / dtf / R["umean"]
            vdown[0] = np.nan
            ec.set_array(vdown)
            i, j, dx, dy = contacts(x, y, r, R["lx"], R["y_lo"])
            seg = [np.stack([np.stack([x[i], y[i]], 1), np.stack([x[i] + dx, y[i] + dy], 1)], axis=1)]
            w = np.nonzero(y - r < R["y_lo"])[0]          # touching the bottom wall
            if len(w):
                seg.append(np.stack([np.stack([x[w], y[w]], 1), np.stack([x[w], np.full(len(w), R["y_lo"])], 1)], 1))
            lc.set_segments(np.concatenate(seg) / a)
            t = R["ft"][f]
            q = min(np.searchsorted(R["t"], t), len(R["t"]) - 1)
            dot.set_data([R["t"][q]], [R["v"][q]])
            txt.set_text(f"t = {t:.0f} t0\nU = {R['v'][q]:.3f} a/t0\ngap = {R['gap'][q]:.2f} a")
            out += [ec, lc, dot, txt]
        return out

    out = Path(o.out) if o.out else HERE.parents[2] / "docs" / "animations" / ("dem_stopgo_" + "_vs_".join(o.tags) + ".mp4")
    out.parent.mkdir(parents=True, exist_ok=True)
    FuncAnimation(fig, update, frames=nf, blit=False).save(out, writer=FFMpegWriter(fps=o.fps, bitrate=3000), dpi=100)
    print(f"wrote {out} ({nf} frames)")


if __name__ == "__main__":
    main()
