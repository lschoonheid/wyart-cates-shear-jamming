"""Plot finite-element settling runs: the speed of the ball U(t), the mean f near the ball, its spectrum, and snapshots of f.

Run:  uv run plot_settling.py runs/<name>.json [more .json ...]
Out:  runs/<name>.png for each run; prints the oscillation statistics of the second half of each run

Statistics of the second half of the run (oscillation_stats, copied from ../2d-fv/plot_settling.py): mean U, peak-to-peak
amplitude, and the frequency from the upward mean crossings.
"""
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.tri as mtri
import numpy as np


def oscillation_stats(t, U, start=0.5):
    """Mean, peak-to-peak and frequency of U over the part t > start * t_end (frequency from upward mean crossings)."""
    t, U = np.asarray(t), np.asarray(U)
    m = t > start * t[-1]
    tt, uu = t[m], U[m]
    mean = uu.mean()
    up = np.where((uu[:-1] < mean) & (uu[1:] >= mean))[0]
    freq = (len(up) - 1) / (tt[up[-1]] - tt[up[0]]) if len(up) > 2 else 0.0
    return {"mean": float(mean), "p2p": float(uu.max() - uu.min()), "freq": float(freq), "n_cycles": max(len(up) - 1, 0)}


def plot(path):
    path = Path(path)
    r = json.loads(path.read_text())
    p = r["params"]
    st = oscillation_stats(r["t"], r["U"])
    snaps = np.load(path.with_suffix(".npz"))
    fig = plt.figure(figsize=(11, 6.5))
    gs = fig.add_gridspec(2, 4, height_ratios=[1, 1.15])
    ax = fig.add_subplot(gs[0, :3])
    ax.plot(r["t"], r["U"], lw=1)
    ax.set(xlabel="t (s)", ylabel="U (m/s), downwards")
    ax2 = ax.twinx()
    ax2.plot(r["t"], r["f_shell"], color="tab:red", lw=0.8, alpha=0.7)
    ax2.set_ylabel("mean f, R < d < 1.5 R", color="tab:red")
    ax2.set_ylim(0, 1)
    ax.set_title(f"FEM, phi = {p['phi']}, mu = {p['mu']*1e3:.0f} g, h = {p['h_ball']*1e3:.1f}/{p['h_near']*1e3:.1f}/"
                 f"{p['h_far']*1e3:.1f} mm  |  2nd half: mean {st['mean']:.3f} m/s, p2p {st['p2p']:.3f} m/s, "
                 f"{st['freq']:.1f} Hz", fontsize=9)
    axs = fig.add_subplot(gs[0, 3])
    t, U = np.asarray(r["t"]), np.asarray(r["U"])
    m = t > 0.5 * t[-1]
    if m.sum() > 10:
        tu = np.linspace(t[m][0], t[m][-1], 4096)
        uu = np.interp(tu, t[m], U[m])
        spec = np.abs(np.fft.rfft(uu - uu.mean()))
        fr = np.fft.rfftfreq(tu.size, tu[1] - tu[0])
        axs.semilogx(fr[1:], spec[1:])
    axs.set(xlabel="frequency (Hz)", ylabel="|FFT U|", title="2nd half", xlim=(0.5, 500))
    n = len(snaps["t"])
    pts, tri, R = snaps["p"], snaps["tri"], float(snaps["R"])
    nv = pts.shape[1]
    T = mtri.Triangulation(np.concatenate([pts[0], -pts[0]]) * 100, np.concatenate([pts[1], pts[1]]) * 100,
                           np.concatenate([tri.T, tri.T[:, ::-1] + nv]))
    for k, idx in enumerate(np.linspace(n // 2, n - 1, 4).astype(int) if n >= 4 else range(n)):
        a = fig.add_subplot(gs[1, k])
        fv = snaps["f"][idx][:nv]                         # the first P2 nodes are the mesh vertices
        a.tripcolor(T, np.concatenate([fv, fv]), vmin=0, vmax=1, cmap="magma", shading="gouraud")
        a.add_patch(plt.Circle((0, 0), R * 100, color="white"))
        a.set(aspect="equal", xlabel="r (cm)", title=f"f, t = {snaps['t'][idx]:.3f} s", ylim=(-6, 10))
        if k == 0:
            a.set_ylabel("z (cm), ball frame")
    fig.tight_layout()
    out = path.with_suffix(".png")
    fig.savefig(out, dpi=110)
    plt.close(fig)
    print(f"{path.name}: {st}  ->  {out.name}")
    return st


if __name__ == "__main__":
    for a in sys.argv[1:]:
        plot(a)
