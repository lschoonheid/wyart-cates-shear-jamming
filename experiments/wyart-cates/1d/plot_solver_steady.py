# /// script
# dependencies = ["matplotlib"]
# ///
"""Plot solver_steady.svg: the steady states of the 1D solver (circles) on the WC flow curves (lines).

Run:  uv run plot_solver_steady.py              (uv installs matplotlib)
or:   pip install matplotlib
      python plot_solver_steady.py
In:   solver_steady.json, next to this script   (make it with simulate_solver_steady.py)
Out:  solver_steady.svg, next to this script
"""
import json
from pathlib import Path

import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
COLOURS = {"0.50": "#2a78d6", "0.55": "#c2571f"}

plt.rcParams.update({"font.family": "serif", "mathtext.fontset": "cm", "font.size": 9,
                     "svg.hashsalt": "solver-steady"})      # same ids in each run: small git diffs

data = json.loads((HERE / "solver_steady.json").read_text())
fig, ax = plt.subplots(figsize=(3.8, 2.9))
for phi, case in data.items():
    ax.loglog(case["flow_curve"]["rate"], case["flow_curve"]["stress"], color=COLOURS[phi], lw=1,
              label=rf"flow curve $\phi={phi}$")
    ax.loglog(case["solver"]["rate"], case["solver"]["stress"], "o", ms=4, mfc="none", color=COLOURS[phi])
ax.set_xlabel(r"$\dot\gamma\,\eta_s/\sigma^*$")
ax.set_ylabel(r"$\sigma/\sigma^*$")
ax.set_title("steady states of the 1D solver (circles)", fontsize=9)
ax.tick_params(which="both", direction="in", top=True, right=True)
ax.legend(fontsize=7, frameon=False)

out = HERE / "solver_steady.svg"
fig.savefig(out, bbox_inches="tight", metadata={"Date": None})
print("wrote", out)
