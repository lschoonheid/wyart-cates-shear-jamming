#!/usr/bin/env bash
# The sequence of runs behind docs/lbm-dem-poc.md. One run at a time (shared machine); 3-5 min per
# calibration run and 20-30 min per heavy-intruder run on an RX 7900 XTX + 8 CPU threads.
# Run:  bash run_all.sh
# Out:  runs/*.json, runs/*_final.npz
set -e
cd "$(dirname "$0")"
export NUMBA_NUM_THREADS=8 OMP_NUM_THREADS=8
run() { uv run simulate_intruder.py "$@" 2>&1 | grep --line-buffered -v "^\[Taichi\]"; }
# mean intruder speed (lattice units) over the last half of a run: start value for the heavy runs
vcal() { uv run python -c "
import json, numpy as np
s = json.load(open('runs/$1.json'))['series']
v = -(np.array(s['vy']) - np.array(s['u_fluid']))
print(f'{v[len(v) // 2:].mean():.3e}')"; }

# 0. scaling check: F_R = 1e-3 (t0 = 667 steps) against F_R = 5e-3 (t0 = 133 steps), same dimensionless run.
#    (These two were run with an earlier body-force balance that let the suspension drift; negligible at rho = 4.)
run --fr 1e-3 --phi 0.78 --mu 1 --load 1 --rho 4 --steps 100000 --nsub 2 --tag fr1e-3_p78_mu1_S1
run --fr 1e-3 --phi 0.78 --mu 1 --load 3 --rho 4 --steps 100000 --nsub 2 --tag fr1e-3_p78_mu1_S3

# 1. calibration: light intruder (rho = 4), intruder "flow curve" U(S), friction on/off, three area fractions
for mu in 1 0; do for S in 1 3 10 30; do
  run --fr 5e-3 --phi 0.78 --mu $mu --load $S --rho 4 --steps 100000 --tag cal_p78_mu${mu}_S${S}
done; done
for phi in 0.80 0.82; do
  for S in 1 3 10; do run --fr 5e-3 --phi $phi --mu 1 --load $S --rho 4 --steps 100000 --tag cal_p${phi#0.}_mu1_S$S; done
  for S in 3 10; do run --fr 5e-3 --phi $phi --mu 0 --load $S --rho 4 --steps 100000 --tag cal_p${phi#0.}_mu0_S$S; done
done

# 2. sensitivity at phi = 0.78, S = 3, mu = 1 (compare with cal_p78_mu1_S3)
L="--phi 0.78 --mu 1 --load 3 --rho 4"
run $L --fr 5e-3 --steps 100000 --hmin 0.0025 --tag sens_hmin0.0025          # lubrication cutoff / 4
run $L --fr 5e-3 --steps 100000 --kn-mult 4 --nsub 4 --tag sens_kn4         # contact stiffness x 4
run $L --fr 3.333e-3 --a 6 --steps 225000 --tag sens_a6                     # 6 nodes per radius (F_R a fixed)
run $L --fr 5e-3 --steps 100000 --seed 2 --tag sens_seed2                   # another packing

# 3. heavy intruder (rho = 1000: slow inertia, eps = t_contact / t_inertia small), suspension held at rest
#    on average (container frame). Start at the calibrated mean speed.
H="--fr 5e-3 --frame suspension --max-wall 2600 --every 100"
run $H --rho 1000 --steps 800000 --phi 0.78 --mu 1 --load 3 --v0 $(vcal cal_p78_mu1_S3) --tag heavy_p78_mu1_S3
run $H --rho 1000 --steps 800000 --phi 0.78 --mu 0 --load 3 --v0 $(vcal cal_p78_mu0_S3) --tag heavy_p78_mu0_S3
run $H --rho 1000 --steps 800000 --phi 0.80 --mu 1 --load 10 --v0 $(vcal cal_p80_mu1_S10) --tag heavy_p80_mu1_S10
run $H --rho 1000 --steps 800000 --phi 0.80 --mu 0 --load 10 --v0 $(vcal cal_p80_mu0_S10) --tag heavy_p80_mu0_S10
run $H --rho 100 --steps 400000 --phi 0.80 --mu 1 --load 10 --v0 $(vcal cal_p80_mu1_S10) --tag heavy_p80_mu1_S10_rho100
run $H --rho 1000 --steps 800000 --phi 0.82 --mu 1 --load 3 --v0 1.5e-3 --tag heavy_p82_mu1_S3

# 4. robustness of the phi = 0.80, S = 10 oscillations and controls
H="--fr 5e-3 --frame suspension --max-wall 2600 --every 100 --rho 1000 --steps 800000 --phi 0.80"
run $H --load 10 --v0 2.0e-3 --mu 1 --hmin 0.0025 --kn-mult 4 --nsub 4 --tag heavy_p80_mu1_S10_stiff  # k_n x 4, h_min / 4
run $H --load 3 --v0 2.5e-3 --mu 0 --tag heavy_p80_mu0_S3        # frictionless at about the same mean speed
run $H --load 10 --v0 2.0e-3 --mu 1 --seed 2 --tag heavy_p80_mu1_S10_seed2   # another packing
run --fr 5e-3 --frame suspension --max-wall 2600 --every 100 --rho 1000 --steps 800000 --phi 0.81 --mu 1 --load 10 --v0 1.5e-3 --tag heavy_p81_mu1_S10
# intruder mass dependence of the period (rho = 100 above, 1000 above)
run --fr 5e-3 --frame suspension --max-wall 2600 --every 100 --rho 300 --steps 500000 --phi 0.80 --load 10 --v0 2.0e-3 --mu 1 --tag heavy_p80_mu1_S10_rho300
run --fr 5e-3 --frame suspension --max-wall 2600 --every 100 --rho 1000 --steps 600000 --phi 0.82 --mu 0 --load 3 --v0 1.5e-3 --tag heavy_p82_mu0_S3   # frictionless control above phi_m
