# /// script
# dependencies = ["numpy", "matplotlib"]
# ///
"""Reproduce Fig. 1 of Wyart and Cates, Phys. Rev. Lett. 112, 098302 (2014): the flow curves p(strain rate).

Run:  uv run plot_fig1.py          (uv installs numpy and matplotlib)
or:   pip install numpy matplotlib
      python plot_fig1.py
Out:  fig1.png, next to this script

Model, in rescaled units (p = P / P*, lambda = 1):
    f(p)     = 1 - exp(-p)                          fraction of frictional contacts
    phi_J(p) = phi_m f(p) + phi_0 (1 - f(p))        jamming fraction, eq. (4)
    rate     = p (phi_J(p) - phi)^2                 eq. (3), solved for the strain rate
"""
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

# ---- Parameters (caption of Fig. 1)
PHI_0 = 0.64        # jamming fraction without friction
PHI_M = 0.58        # jamming fraction with friction

# ---- Curves: phi, label in the legend of the paper, colour, line style
# The legend of the paper is rounded. With the rounded phi, some curves do not agree with the printed curves.
# Five values of phi (marked "fit") are thus fitted to the printed figure. They are not given in the paper.
CURVES = [
    (0.472, "0.472", "blue", "-"),
    (0.508, "0.508", "green", "-"),
    (0.544, "0.544", "red", "-"),
    (0.5536, "0.554", "black", "--"),        # fit
    (0.5608, "0.561", "darkviolet", "-"),    # fit
    (0.568, "0.568", "y", "-"),
    (0.5752, "0.575", "lime", "-"),          # fit
    (0.5776, "0.578", "blue", "-"),          # fit
    (0.58, "0.58", "green", ":"),
    (0.592, "0.59", "red", ":"),             # fit
]


def phi_j(p):
    f = 1 - np.exp(-p)
    return PHI_M * f + PHI_0 * (1 - f)


def strain_rate(p, phi):
    return p * (phi_j(p) - phi) ** 2


# ---- Plot: choose p, then calculate the strain rate. Thus the S-shape needs no equation solver.
p = np.logspace(-1, 2, 2000)
fig, ax = plt.subplots(figsize=(5.2, 5.4))
for phi, label, colour, style in CURVES:
    flows = phi_j(p) > phi                          # for phi > phi_m the suspension jams at a finite p
    ax.plot(strain_rate(p[flows], phi), p[flows], style, color=colour, lw=1.4, label=label)

ax.set(xscale="log", yscale="log", xlim=(1.7e-5, 0.87), ylim=(0.1, 100),
       xlabel=r"Rescaled strain rate $\dot\gamma$", ylabel=r"Rescaled pressure $p$")
ax.annotate("", xy=(1e-4, 31), xytext=(0.13, 6.3), arrowprops={"arrowstyle": "-|>", "color": "black", "lw": 1.4})
ax.text(2.3e-5, 45, r"Growing $\phi$", fontsize=12)
ax.tick_params(which="both", direction="in", top=True, right=True)
ax.legend(title=r"$\phi$", loc="lower right", fontsize=8, fancybox=False, edgecolor="black")

out = Path(__file__).resolve().parent / "fig1.png"
fig.savefig(out, dpi=200, bbox_inches="tight")
print("wrote", out)
