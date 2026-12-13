# /// script
# dependencies = ["numpy", "matplotlib"]
# ///
"""Reproduce Fig. 2 of Wyart and Cates, Phys. Rev. Lett. 112, 098302 (2014): the phase diagram (phi, strain rate).

Run:  uv run plot_fig2.py          (uv installs numpy and matplotlib)
or:   pip install numpy matplotlib
      python plot_fig2.py
Out:  fig2.png, next to this script

Model, in rescaled units (p = P / P*, lambda = 1), with DELTA = phi_0 - phi_m:
    phi_J(p) = phi_m + DELTA exp(-p)                eq. (4) with f(p) = 1 - exp(-p)
    rate     = p (phi_J(p) - phi)^2                 eq. (3), solved for the strain rate

The blue lines are the turning points of the flow curves of Fig. 1, where d(rate)/dp = 0:
    (phi_J - phi) + 2 p d(phi_J)/dp = 0
    phi  = phi_m + DELTA (1 - 2 p) exp(-p)
    rate = p (2 DELTA p exp(-p))^2
The two lines meet where phi is smallest: p = 3/2. This tip is phi_DST.
"""
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

# ---- Parameters (caption of Fig. 1)
PHI_0 = 0.64        # jamming fraction without friction
PHI_M = 0.58        # jamming fraction with friction
DELTA = PHI_0 - PHI_M
P_TIP = 1.5         # pressure at the tip


def phi_j(p):
    return PHI_M + DELTA * np.exp(-p)


def turning_phi(p):
    return PHI_M + DELTA * (1 - 2 * p) * np.exp(-p)


def turning_rate(p):
    return p * (2 * DELTA * p * np.exp(-p)) ** 2


# ---- Main figure: the strain rate is in units of 1e-3
fig, ax = plt.subplots(figsize=(5.6, 6.2))
p_up = np.linspace(0, P_TIP, 500)                   # upper line: the stress jumps up
p_down = np.linspace(P_TIP, 20, 2000)               # lower line: the stress jumps down
for p in (p_up, p_down):
    ax.plot(turning_phi(p), 1e3 * turning_rate(p), color="blue", lw=2.4)

rate_m = 1e3 * turning_rate(0.5)                    # upper line at phi = phi_m: there p = 1/2
ax.plot([PHI_M, PHI_M], [rate_m, 3], color="black", lw=1.5)
ax.plot([PHI_M, PHI_M], [0, rate_m], ":", color="black", lw=1.2)

ax.set(xlim=(0.53, 0.64), ylim=(0, 3), xlabel=r"Packing fraction $\phi$", ylabel=r"Rescaled strain rate ($\times 10^{-3}$)")
ax.tick_params(direction="in", top=True, right=True)
ax.text(0.5335, 2.84, "A: Frictional Flow", color="red", fontsize=12)
ax.text(0.5425, 0.05, "B: Frictionless Flow", color="magenta", fontsize=12)
ax.text(0.5895, 1.05, "C: Jammed,\nno flow possible", fontsize=12)
ax.text(0.5735, 0.27, "Hysteresis", color="blue", fontsize=9, weight="bold", style="italic")
ax.annotate("", xy=(0.566, 0.9), xytext=(0.566, 2.74), arrowprops={"arrowstyle": "-|>", "color": "red", "lw": 1.5})
ax.annotate("", xy=(0.5966, 0.24), xytext=(0.5966, 0), arrowprops={"arrowstyle": "-|>", "color": "magenta", "lw": 2})

# ---- Inset: the same diagram with the pressure on the vertical axis
inset = ax.inset_axes([0.50, 0.53, 0.475, 0.44])
p = np.linspace(0, 5, 500)
inset.plot(turning_phi(p), p, color="blue", lw=1.2)     # limit of the DST region
inset.plot(phi_j(p), p, color="green", lw=1.2)          # jamming: phi = phi_J(p)
inset.axvline(PHI_M, color="grey", ls=":", lw=0.8)
inset.set(xlim=(0.53, 0.64), ylim=(0, 5), xticks=[0.58, 0.64], yticks=[2])
inset.text(0.5255, 4.6, r"$p$", fontsize=10)
inset.tick_params(direction="in", labelsize=8)
for x, y, name in [(0.546, 4.0, "A"), (0.557, 0.12, "B"), (0.612, 3.5, "C"), (0.563, 1.55, "DST")]:
    inset.text(x, y, name, fontsize=11)

out = Path(__file__).resolve().parent / "fig2.png"
fig.savefig(out, dpi=200, bbox_inches="tight")
print("wrote", out)
print(f"tip: phi_DST = {turning_phi(P_TIP):.4f}, strain rate = {turning_rate(P_TIP):.2e}")
