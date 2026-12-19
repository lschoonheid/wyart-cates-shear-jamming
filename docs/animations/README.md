# Animations: settling ball with the jamming visualised

All runs are short re-runs of the pinned cases from `docs/overnight-results.md`, with dense frame output.

| file | method | what you see |
|---|---|---|
| `fv_anim_es6_h1.25_phi0.460_mu0.05.mp4` (+ `.gif`) | finite volume, axisymmetric sphere, phi = 0.46, 50 g, 6 cm container, eta_s = 6 mPa s, no ell | main result, ~3.8 Hz stop-go cycle; jammed patches form beside the ball, a frictional band grows to the wall and brakes the ball, then relaxes |
| `fv_anim_es6_ell2_Rc0.15_long_phi0.460_mu0.05.mp4` | same, ell = 2 mm, 15 cm container, h = 2.5 mm, 6 s | wall-free oscillation (~1.7 Hz after a slow onset at ~2 s); the frictional cloud never reaches the wall |
| `lbm_rb2600_phi0.4580_nr40_T3_half_ell2mm_gpu.mp4` | surrogate LBM, planar cylinder, phi = 0.458, ell = 2 mm, R/dx = 40 | clean 4 Hz sawtooth: frictional wings bridge from the cylinder to the channel walls |
| `lbm_rb2600_phi0.4580_nr80_T4_half_ell0.5mm_gpu.mp4` | surrogate LBM, ell = 0.5 mm, R/dx = 80 | converged small-ell cycle (~1.15 Hz): thin jammed arches anchored at the walls lift off and re-form |
| `dem_p80_mu1_vs_mu0.mp4` | LBM-DEM, 1617 disks, phi = 0.80, heavy intruder; friction mu = 1 (left) vs mu = 0 (right) | disks coloured by downward speed relative to the mean intruder speed: the bright plug moves with the intruder; red lines are touching contacts (frictional when mu = 1). With friction the intruder speed fluctuates; without it it settles steadily |
| `fv_bot2_es6_phi0.460_mu0.05.mp4` | finite volume with a container bottom (grey, rising in the ball frame), phi = 0.46, 50 g | bulk stop-go oscillation, then one abrupt brake at a gap of ~1.4 cm when a jammed layer bridges ball and floor; slow creep afterwards (`docs/stop-go-near-bottom.md`) |
| `fv_bot2_es6_phi0.455_mu0.05.mp4` | same, phi = 0.455 (no bulk oscillation) | steady settling, then the same brake at ~1.4 cm |
| `fv_shp_R2_cylinder_phi0.460_mu0.05.mp4` | finite volume, flat-ended cylinder, R = 2 cm, L = 4 cm, 50 g | 3.8 Hz, as the sphere; jams start at the edges and sides, not under the flat face (`docs/shape-study.md`) |
| `fv_shp_R2_rod_phi0.460_mu0.05.mp4` | same, long rod with a flat tip | 2.9 Hz; jammed bands along the whole side of the rod |
| `fv_shp_R2_cappedrod_phi0.460_mu0.05.mp4` | same, long rod with a hemispherical tip | 2.7 Hz; the tip shape barely matters |
| `dem_stopgo_W_p80_mu1_S10_vs_W_p80_mu0_S10.mp4` | LBM-DEM with a bottom wall, friction (left) vs none (right) | with friction: repeated full stops above the wall as a contact network bridges intruder and wall; without: smooth approach, hits the wall (`docs/lbm-dem-stopgo.md`) |
| `dem_stopgo_W_p80_mu1_S10.mp4`, `dem_stopgo_W_p80_mu1_S10_rho10.mp4`, `dem_stopgo_rho1000_vs_rho10.mp4` | same, single runs and heavy vs light intruder | stop-go sequences in a fixed lab view |

How to read the continuum/LBM panels:
- Colour is the frictional fraction f of Wyart–Cates (0: lubricated contacts, 1: all contacts frictional).
- The cyan contour encloses the region where the viscosity has reached the cap (eta = 1e5 eta_s): effectively solid, i.e. jammed.
- The view is in the ball (cylinder) frame: the suspension streams upward past the ball. Grey bars mark the container
  walls. The right panels show the ball speed and the depth fallen, with the current time marked in red.
- The no-ell finite-volume run shows grid-scale streaks in f: the local model has no length scale, so the
  jammed bands shrink to the grid (see "Not settled" in `overnight-results.md`). The ell runs are smooth.

The particle panels are qualitative (2D, periodic box, intruder 1000x the fluid density). Speeds are in a/t0 (a: small
disk radius, t0: viscous time scale of the repulsion). The colour is normalised by each run's own mean intruder
speed, so the plug size can be compared between panels but the absolute speeds cannot (mu = 0 is ~5x faster).

`preview/*.gif`: reduced GIFs of three of the MP4s for the top-level README (ffmpeg, 6–10 fps, 420–600 px wide).

Regenerate:
- `experiments/wyart-cates/2d-fv/animate_settling.py runs/<name>.json` (needs `simulate_settling.py --snapshots 300`)
- `experiments/wyart-cates/2d-lbm/animate_frames.py frames_<tag>.npz` (needs `simulate_settling_cylinder_gpu.py --frames 300`)
- `experiments/wyart-cates/2d-lbm-dem/animate_intruder.py TAG [TAG]` (needs `simulate_intruder.py --frame-every 1000`)

## Finite volume with the smoothing length ℓ = 2 mm (used in the top-level README)

The same cases as above, re-run with ℓ = 2 mm: smooth f fields without grid-scale stripes, but different numbers
(smaller oscillation, lower mean speed, slightly higher frequency).

| file | case | result |
|---|---|---|
| `fv_ell2_main_phi0.460_mu0.05.mp4` | sphere, φ = 0.46, 50 g, 6 cm container | 4.4 Hz, speed ~0.02–0.04 m/s (ℓ = 0: 3.8 Hz, 0.025–0.12 m/s) |
| `fv_ell2_bot_phi0.460_mu0.05.mp4` | same, with a container bottom | brake at a gap of ~0.3 cm, then creep |
| `fv_ell2_bot_phi0.455_mu0.05.mp4` | φ = 0.455 (no bulk oscillation), with a bottom | brake at ~1.3 cm, then creep |
| `fv_ell2_shp_R2_cylinder_phi0.460_mu0.05.mp4` | flat cylinder, R = 2 cm, L = 4 cm | 4.1 Hz |
| `fv_ell2_shp_R2_rod_phi0.460_mu0.05.mp4` | long rod, flat tip | 3.85 Hz |
| `fv_ell2_shp_R2_cappedrod_phi0.460_mu0.05.mp4` | long rod, round tip | 3.75 Hz |
