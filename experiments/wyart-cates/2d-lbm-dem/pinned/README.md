# Pinned result: LBM-DEM particle simulation (2026-12-14, ~08:00)

2D lattice Boltzmann fluid (D2Q9, partially saturated cells) + DEM disks with the critical-load model (repulsion,
regularised lubrication, Coulomb friction above the repulsion), ~1600 bidisperse disks, intruder radius 8 a, box 80 a x 120 a.
Full write-up: `docs/lbm-dem-poc.md`.

Verified by the lead from the figures copied here:
- `fig_series_p80_heavy.png`: phi = 0.80 (just below the frictional shear-jamming fraction phi_m ~ 0.81 of this setup),
  heavy intruder (rho = 1000 rho_f), load S = 10: with friction (mu = 1) the speed fluctuates strongly for the whole
  6000 t0 (between ~0.03 and ~0.15 a/t0, quasi-periodic, period 340-470 t0, peak-to-trough ~70 % of the mean);
  with mu = 0 at the same load (U = 0.46) and at a matched speed (S = 3, U = 0.14) the intruder settles steadily.
- `fig_series_p81_p82_heavy.png`: at phi = 0.81-0.82 with friction, stop-go (the speed drops to ~0 repeatedly);
  mu = 0 at phi = 0.82 is steady.
- `fig_period_mass.png`: period ~ sqrt(intruder mass); unchanged with 4x stiffer contacts.
- `fig_flow_curve.png`: friction turns continuous thickening (phi = 0.78) into shear jamming (phi = 0.82).
Caveats: qualitative only (2D, small periodic box, intruder density 1000 rho_f to reach Richards' epsilon ~ 1e-5);
the oscillation is noisy/quasi-periodic, not a clean limit cycle; 1-2 runs per condition; pore pressure mostly absent
(shrunken hydrodynamic radius).
