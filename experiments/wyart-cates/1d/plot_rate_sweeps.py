# /// script
# dependencies = ["numpy", "matplotlib"]
# ///
"""Plot rate_sweeps.svg: stress jumps and hysteresis when the strain rate increases and decreases.

Run:  uv run plot_rate_sweeps.py                (uv installs numpy and matplotlib)
or:   pip install numpy matplotlib
      python plot_rate_sweeps.py
In:   rate_sweeps.json, next to this script     (make it with simulate_rate_sweeps.py)
Out:  rate_sweeps.svg, next to this script

Grey line: steady flow curve (formula). Grey band: strain rates for which two stable states are possible.
"""
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).resolve().parent
UP, DOWN, GREY = "#b4227a", "#2a78d6", "#85837d"
PANELS = [("ramp", "ramp, 61 rates"), ("steps7", "7 steps")]

plt.rcParams.update({"font.family": "serif", "mathtext.fontset": "cm", "font.size": 9,
                     "svg.hashsalt": "rate-sweeps"})        # same ids in each run: small git diffs

data = json.loads((HERE / "rate_sweeps.json").read_text())
curve, turning = data["flow_curve"], data["turning_rates"]

# ---- Plot: all strain rates are multiplied by 100
fig, axs = plt.subplots(1, 2, figsize=(7, 2.9), sharey=True)
for ax, (name, title) in zip(axs, PANELS):
    sweep = data["sweeps"][name]
    rate = 100 * np.array(sweep["rate"])
    ax.axvspan(100 * turning["down"], 100 * turning["up"], color=GREY, alpha=0.15, lw=0)
    ax.plot(100 * np.array(curve["rate"]), curve["stress"], color=GREY, lw=0.9)
    ax.plot(rate, sweep["stress_up"], "o-", ms=2.5, lw=0.9, color=UP, label="up")
    ax.plot(rate, sweep["stress_down"], "s--", ms=2.5, lw=0.9, color=DOWN, label="down")
    ax.set_xlabel(r"$\dot\gamma\,\eta_s/\sigma^* \times 10^2$")
    ax.set_title(title, fontsize=9)
    ax.set_xlim(0.7, 1.25)
    ax.tick_params(direction="in", top=True, right=True)
axs[0].set_ylabel(r"$\sigma/\sigma^*$")
axs[0].legend(fontsize=8, frameon=False)

out = HERE / "rate_sweeps.svg"
fig.savefig(out, bbox_inches="tight", metadata={"Date": None})
print("wrote", out)
