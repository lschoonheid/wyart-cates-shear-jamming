# Pinned result: surrogate LBM (lattice Boltzmann with the Wyart-Cates viscosity), 2026-12-14 ~04:50

Planar 2D (cylinder R = 2 cm in a 12 cm channel, half channel with a symmetry plane), D2Q9 TRT on the GPU,
Richards et al. 2019 cornstarch parameters with eta_s = 1 mPa s, phi = 0.458, cylinder density 2600 kg/m^3,
viscosity cap 1e5 eta_s, start from rest.

- With the nonlocal length ell = 2 mm (f_hat of the stress smoothed over ell): a clean periodic sawtooth limit cycle,
  4.00 Hz, U swinging ~0.02 <-> 0.18 m/s, mean ~0.09 m/s. The same at R/dx = 20, 40 and 60, for dt/2, for a longer
  window and for cap 1e5 vs 1e6 (`settling_key_runs.png`, bottom panel; run files copied here).
- Without ell: sustained but irregular stop-go oscillations (2-3.7 Hz, 12 s), unchanged with R/dx = 20 -> 40, but the jammed
  layers are 1-3 cells thick at any resolution, and the result depends on the cap (1e4: steady).
- Mechanism: jammed bands bridge the cylinder to the channel walls, brake it, then relax.
Full details and validation (Schaefer-Turek 2D-1: C_D within 0.4-1.4 %): `docs/lbm-feasibility.md`, `../README.md`.

## Update 06:45: the limit ell -> 0 (with ell resolved) converges, to a slower cycle

Same case, ell scanned downwards with the lattice refined so that ell spans >= 4 nodes (runs by the lead, files copied here):

| ell (mm) | R/dx | mean U (m/s) | swing (m/s) | period (s) / frequency |
|---|---|---|---|---|
| 2 | 20-60 | 0.090 | 0.02 <-> 0.18 | 0.25 / 4.0 Hz |
| 1 | 40 | 0.085 | ~0.14 p2p | 0.25-0.27 / 3.7-4.0 Hz |
| 0.5 | 80 | 0.080 | 0.03 <-> 0.15 | ~0.87 / 1.15 Hz |
| 0.25 | 160 | 0.082 | 0.04 <-> 0.155 | ~0.86 / 1.15 Hz |

The mean speed and the amplitude change only a little with ell, but the period jumps between ell = 1 and 0.5 mm and
then stays the same: ell = 0.5 and 0.25 mm give the same sawtooth limit cycle (slow re-acceleration over ~0.7 s, sudden
braking by thin jammed arches anchored at the channel walls). For ell >= 1 mm the jammed bands are as thick as ell
forces them to be (a different regime). So the converged answer of this planar model is ~1.15 Hz, mean ~0.08 m/s;
the unregularised runs (ell = 0, R/dx = 20/40) cannot resolve the thin arches and give irregular 2-3.7 Hz drops.
(The script's "peak frequency" of 1.00 Hz is the FFT bin; the period was read from the time series.)

## Update 07:15: does the converged (ell = 0.5 mm) cycle need the walls?

Same case, ell = 0.5 mm, R/dx = 80, 4 s, wider channels (option `--half-width`, added by the lead):
| half-width | mean U (m/s) | p2p (m/s) | character |
|---|---|---|---|
| 6 cm | 0.080 | 0.12 | clean sawtooth, period ~0.87 s; jammed arches anchored at the walls |
| 10 cm | 0.216 | 0.098 | intermediate |
| 15 cm | 0.264 | 0.053 | small irregular fluctuations; jammed fingers grow but do not reach the walls |
So in the converged small-ell limit of this planar model, the large stop-go cycle is wall-anchored; without walls only weak,
irregular fluctuations remain (within 4 s). With ell = 2 mm, by contrast, the finite-volume solver finds clean limit cycles
without wall contact (planar 15 cm: 4.2 Hz; axisymmetric 15 cm: 1.7 Hz, see `../../2d-fv/pinned/README.md` v4).
Open: which regime is physical depends on the true nonlocal length of the suspension (a few particle sizes ~ 0.05-0.1 mm
for cornstarch, i.e. the small-ell regime).
