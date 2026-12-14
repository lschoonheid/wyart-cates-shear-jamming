# Shape study: why does von Kann's flat-bottomed cylinder behave differently?

Von Kann et al. (Sec. III E, IV C): a hollow cylinder, 1.5 cm in diameter with a flat bottom and longer than the bath is
deep, oscillates in the bulk with a much larger amplitude than the ball, at about half the frequency. Its fitted drag
branches are ~2x further apart (B1 = 3, B2 = 35 against 7 and 18), and it shows more stop-go cycles near the bottom.
The experiment changes four things at once: flat bottom, smaller diameter, more side area, and buoyancy that changes
with depth. The simulations separate them.

Setup: finite volume, axisymmetric (`2d-fv`, `--shape`), Richards' cornstarch parameters with eta_s = 6 mPa s,
phi = 0.46, 6 cm container, start from rest. Shapes (`ballsolver.Params.shape`):
- sphere;
- `cylinder`: flat-ended, length L, centred on the origin;
- `rod`: flat tip at z = 0, extending through the top of the domain (the side drag acts over the 12 cm above the tip);
- `capped_rod`: the same rod with a hemispherical tip.

## 1. Shape only: body radius 2 cm, mu = 50 g, h = 1.25 mm, 3 s (second half analysed)

| body | frequency | peak-to-peak | mean speed | cycles analysed |
|---|---|---|---|---|
| sphere (main result) | 3.8 Hz | 0.106 m/s | 0.071 m/s | 5 |
| flat cylinder, L = 4 cm | 3.8 Hz | 0.090 m/s | 0.071 m/s | 5 |
| long rod, flat tip | 2.9 Hz | 0.082 m/s | 0.080 m/s | 3 |
| long rod, hemispherical tip | 2.7 Hz | 0.094 m/s | 0.070 m/s | 3 |

Figures: `2d-fv/pinned/shp_R2_*.png` (with the run JSONs); animation `docs/animations/fv_shp_R2_rod_phi0.460_mu0.05.mp4`.

- **A flat bottom alone changes nothing** (cylinder vs sphere). Under the flat face the material barely shears (a dead
  zone moves with the body), so no jam forms there; the jammed bands start at the edges and the sides.
- **Side area lowers the frequency by ~25–30 %** (rods vs sphere and cylinder). Jammed bands form along the whole side
  of the rod and bridge to the container wall, so a longer body has a longer jammed region to build and break.
- **Tip shape doesn't matter** (flat vs hemispherical rod tip: 2.9 vs 2.7 Hz).
- Compared with the experiment: the side area moves the frequency in the observed direction (cylinder at half the
  ball's frequency), though by less. The larger amplitude of the cylinder is not reproduced.
- Caveat: the rods give only ~3 cycles in 1.5 s; the frequencies are ±10 %.

## 2. Von Kann's size: body radius 0.75 cm, mu = 20 g, h = 0.625 mm

First attempt (`shp_R0.75_*`, 2 s, domain 5 cm below the body): not usable. All three bodies push a jammed column
ahead of them that reaches the inflow boundary 5 cm below, where unjammed suspension enters. The traces are irregular.
Physically interesting: a small body drives a long jammed plug in front of it, like the "cone-shaped jammed region
below the sphere" von Kann mention for their narrow container.
Re-run with 12 cm below the body and 3 s (`shp2_R0.75_*`): results to be added.

## Not covered
- The buoyancy that changes with depth (the rod piercing the free surface): the ball-frame domain has no free surface.
- Shape effects on the stop-go near the bottom (flat vs round in the bottom tests): not yet run.
