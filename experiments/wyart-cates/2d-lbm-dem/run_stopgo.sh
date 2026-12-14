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

# 2. other load (S = 3) and phi = 0.78 (steady settling in the bulk with both mu: any stop-go is wall-induced)
run $W --rho 1000 --steps 800000 --phi 0.80 --mu 1 --load 3 --v0 1.3e-3 --tag W_p80_mu1_S3
run $W --rho 1000 --steps 600000 --phi 0.78 --mu 1 --load 3 --v0 5.0e-3 --tag W_p78_mu1_S3
run $W --rho 1000 --steps 600000 --phi 0.78 --mu 0 --load 3 --v0 7.0e-3 --tag W_p78_mu0_S3

# 3. robustness and mechanism at phi = 0.80, mu = 1, S = 10: another packing; a 10x lighter intruder (inertia);
#    hydrodynamic radius shrink 0.1 a / 0.3 a instead of 0.2 a (less / more permeable packing)
P="--phi 0.80 --mu 1 --load 10 --v0 2.0e-3 --steps 600000"
run $W $P --rho 1000 --seed 2 --tag W_p80_mu1_S10_seed2
run $W $P --rho 100 --tag W_p80_mu1_S10_rho100
run $W $P --rho 1000 --shrink 0.1 --tag W_p80_mu1_S10_shrink0.1
run $W $P --rho 1000 --shrink 0.3 --tag W_p80_mu1_S10_shrink0.3
# lubrication prefactor x 4 = the 2D cylinder squeeze-flow value 3 sqrt(2) pi (see validate_walls.py)
run $W $P --rho 1000 --lub-mult 4 --tag W_p80_mu1_S10_lub4
# load S = 30, and a nearly neutrally buoyant intruder (rho = 10; mass only, the weight is set by S)
run $W $P --rho 1000 --load 30 --v0 3.0e-3 --tag W_p80_mu1_S30
run $W $P --rho 10 --tag W_p80_mu1_S10_rho10
# contact stiffness x 4 (and h_min / 4, 4 sub-steps): is the near-wall cycling elastic ringing of the heavy intruder?
run $W $P --rho 1000 --kn-mult 4 --nsub 4 --hmin 0.0025 --tag W_p80_mu1_S10_stiff
