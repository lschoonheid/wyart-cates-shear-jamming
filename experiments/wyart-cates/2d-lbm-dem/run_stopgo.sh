#!/usr/bin/env bash
# Stop-go runs near a bottom wall (docs/lbm-dem-stopgo.md). Walled box 80 a x 160 a (320 x 640 nodes),
# intruder R = 8 a starting with its centre 3 diameters below the top wall (gap to the bottom 104 a).
# Each run 10-40 min on an RX 7900 XTX + 1 CPU core (the DEM is serial); several can share the GPU.
# Run:  bash run_stopgo.sh            (or copy single lines)
# Out:  runs/W_*.json, runs/W_*_final.npz, runs/W_*_frames.npz; then plot_stopgo.py, animate_stopgo.py
set -e
cd "$(dirname "$0")"
export NUMBA_NUM_THREADS=2 OMP_NUM_THREADS=2
run() { uv run simulate_intruder.py "$@" 2>&1 | grep --line-buffered -v "^\[Taichi\]"; }
W="--walls --ny 640 --fr 5e-3 --every 100 --frame-every 1000 --rest-stop 150000 --max-wall 2700"

# 1. main comparison: phi = 0.80, heavy intruder (rho = 1000), friction on/off; mu = 0 at the same load and at
#    about the same bulk speed (S = 3)
run $W --rho 1000 --steps 600000 --phi 0.80 --mu 1 --load 10 --v0 2.0e-3 --tag W_p80_mu1_S10
run $W --rho 1000 --steps 600000 --phi 0.80 --mu 0 --load 10 --v0 1.4e-2 --tag W_p80_mu0_S10
run $W --rho 1000 --steps 600000 --phi 0.80 --mu 0 --load 3 --v0 4.0e-3 --tag W_p80_mu0_S3
