# Why a ball settling in cornstarch oscillates: simulating the Wyart–Cates model

The "going beyond" part of our literature review on Wyart & Cates (2014), Richards et al. (2019)
and von Kann et al. (2013).

Simulations of a ball settling in a dense shear-thickening (cornstarch) suspension. The question: do they reproduce
the velocity oscillations measured by von Kann et al., PRE 87, 042301 (2013)? The model is Wyart–Cates (WC)
with the time-dependent frictional-contact fraction of Richards et al., PRL (2019).

**Result:** three independent methods give sustained oscillations of the settling body, all by the same mechanism.
Frictional contacts build up in front of the body, the drag rises and the body slows down; then the contacts relax.
The frequency (1–5 Hz) and speed (0.03–0.3 m/s) are an order of magnitude below the experiment (40–47 Hz, 0.5–0.9 m/s).
The 0D model already predicts this gap, so it is a limit of the model, not of the numerics.
Summary: [`docs/overnight-results.md`](docs/overnight-results.md).

## The model without space: 0D and 1D

**0D: the Wyart–Cates flow curves** ([`0d/`](experiments/wyart-cates/0d/)). These reproduce Fig. 1 and 2 of
Wyart & Cates, PRL 112, 098302 (2014), from the algebraic equations alone. Left: above a critical packing fraction the
flow curve becomes S-shaped, so the strain rate falls while the stress rises (discontinuous shear thickening, DST).
Right: the phase diagram, with frictionless flow, frictional flow, the hysteresis region between them, and jamming.
An interactive animation from Fig. 1 to Fig. 2 is in
[`wyart-cates-2014-animation-fig1-to-fig2.html`](experiments/wyart-cates/0d/wyart-cates-2014-animation-fig1-to-fig2.html) (download and open it in a browser).

<p>
  <img src="experiments/wyart-cates/0d/fig1.png" width="40%" alt="WC flow curves: pressure vs strain rate for growing phi">
  <img src="experiments/wyart-cates/0d/fig2.png" width="44%" alt="WC phase diagram: frictional, frictionless, jammed">
</p>

**1D: a sheared gap** ([`1d/`](experiments/wyart-cates/1d/)). The suspension sits between a wall at rest and a moving wall,
with parameters from Hermes et al., J. Rheol. 60, 905 (2016). Left: when the stress is imposed, the solver's steady states
(circles) lie on the WC flow curves, including the backward-bending part at φ = 0.55. Right: when the rate is imposed,
the stress jumps up at one critical rate on the way up and jumps down at a lower one on the way down. That is hysteresis.

<p>
  <img src="experiments/wyart-cates/1d/solver_steady.svg" width="40%" alt="1D steady states on the WC flow curves">
  <img src="experiments/wyart-cates/1d/rate_sweeps.svg" width="58%" alt="1D rate sweeps up and down: hysteresis">
</p>

**0D settling ball** ([`oscillations/`](experiments/wyart-cates/oscillations/)). The ball's equation of motion
is coupled to the relaxation equation for f (Richards type), with no flow field. Left: linear stability of steady settling
for a 2 cm ball. Sustained oscillations (orange) occur only in a narrow band of light balls near φ_m. Right: one point in
that band, φ = 0.454 and 60 g. A small kick away from the steady state grows. Larger disturbances (an impact, a jammed
start, a start with no contacts) settle onto the same limit cycle of about 5 Hz.
`stability_map.py` computes the same map against the buoyancy-corrected mass.

<p>
  <img src="experiments/wyart-cates/oscillations/figures/stability_map.png" width="100%" alt="0D ball: stability map and oscillation frequency vs phi and mass">
  <img src="experiments/wyart-cates/oscillations/figures/impact_vs_perturb.png" width="100%" alt="0D ball: speed and f vs time and phase portrait for four initial conditions">
</p>

## Animations

Full-resolution MP4s and how to read the panels: [`docs/animations/`](docs/animations/README.md).
The GIFs below are reduced previews.

**Continuum, finite volume.** Axisymmetric sphere, φ = 0.46, 50 g ball, 6 cm container, smoothing length ℓ = 2 mm.
Sustained oscillation at about 4.4 Hz (speed between ~0.02 and 0.04 m/s). Colour is the frictional fraction f, and the
cyan contour marks jammed regions. Jammed wings grow beside the ball and brake it, then relax.
([MP4](docs/animations/fv_ell2_main_phi0.460_mu0.05.mp4); without ℓ: 3.8 Hz and a ~4x larger oscillation, but with
grid-scale stripes in f: [MP4](docs/animations/fv_anim_es6_h1.25_phi0.460_mu0.05.mp4))

![Finite-volume settling ball: stop-go cycle](docs/animations/preview/fv_stopgo.gif)

**Surrogate lattice Boltzmann.** The WC viscosity sets the local LBM relaxation time. Planar cylinder, φ = 0.458,
regularisation length ℓ = 2 mm. Clean 4 Hz sawtooth: frictional wings bridge from the cylinder to the channel walls.
([MP4](docs/animations/lbm_rb2600_phi0.4580_nr40_T3_half_ell2mm_gpu.mp4))

![Surrogate LBM settling cylinder: 4 Hz sawtooth](docs/animations/preview/lbm_ell2mm.gif)

**Particles, LBM–DEM.** 1617 disks at φ = 0.80 around a heavy intruder, with friction μ = 1 (left) and without (right).
Disks are coloured by their downward speed relative to the mean intruder speed. Red lines are contacts.
With friction the intruder speed fluctuates; without friction the intruder settles steadily, about 5× faster.
([MP4](docs/animations/dem_p80_mu1_vs_mu0.mp4))

![LBM-DEM intruder with and without friction](docs/animations/preview/dem_mu1_vs_mu0.gif)

**Body shape: flat cylinder and rod vs ball.** Von Kann's flat-bottomed cylinder (1.5 cm, longer than the bath is deep)
oscillated at about half the ball's frequency, with a larger amplitude. The experiment changes several things at once,
so we changed one at a time in the simulation. Left: a flat-ended cylinder (radius 2 cm, 4 cm long). Right: a long rod
with a flat tip. Jams start at the edges and sides, not under the flat face; along the rod's side, jammed regions
form over its length. Animations with ℓ = 2 mm:
([cylinder MP4](docs/animations/fv_ell2_shp_R2_cylinder_phi0.460_mu0.05.mp4),
[rod MP4](docs/animations/fv_ell2_shp_R2_rod_phi0.460_mu0.05.mp4),
[round-tipped rod MP4](docs/animations/fv_ell2_shp_R2_cappedrod_phi0.460_mu0.05.mp4); without ℓ:
[cylinder](docs/animations/fv_shp_R2_cylinder_phi0.460_mu0.05.mp4),
[rod](docs/animations/fv_shp_R2_rod_phi0.460_mu0.05.mp4),
[round-tipped rod](docs/animations/fv_shp_R2_cappedrod_phi0.460_mu0.05.mp4))

![Finite-volume shape study: flat cylinder (left) and long rod (right)](docs/animations/preview/fv_shapes.gif)

Frequencies (same radius 2 cm, same buoyancy-corrected mass 50 g, φ = 0.46, 6 cm container; second half of a 3 s run),
without and with the smoothing length ℓ:

| body | ℓ = 0: frequency | ℓ = 0: peak-to-peak / mean speed | ℓ = 2 mm: frequency | ℓ = 2 mm: peak-to-peak / mean speed |
|---|---|---|---|---|
| sphere | 3.8 Hz | 0.106 / 0.071 m/s | 4.4 Hz | 0.026 / 0.029 m/s |
| flat cylinder, 4 cm long | 3.8 Hz | 0.090 / 0.071 m/s | 4.1 Hz | 0.030 / 0.031 m/s |
| long rod, flat tip | 2.9 Hz | 0.082 / 0.080 m/s | 3.85 Hz | 0.031 / 0.028 m/s |
| long rod, round tip | 2.7 Hz | 0.094 / 0.070 m/s | 3.75 Hz | 0.032 / 0.029 m/s |

- With and without ℓ: the flat bottom barely matters, the tip shape doesn't matter, and the long side area lowers the
  frequency (by ~25–30 % without ℓ, ~13–15 % with ℓ = 2 mm). This points to the side area, not the flat bottom, as the
  cause of the cylinder's lower frequency in the experiment, though the size of the effect depends on ℓ. The cylinder's
  larger amplitude is not reproduced, and absolute frequencies are ~10x below the experiment for all shapes, so only the
  ratios compare (rod/sphere 0.66–0.87 in the model, ~0.5 in the experiment).
- **Model used:** the axisymmetric finite-volume solver ([`2d-fv/`](experiments/wyart-cates/2d-fv/), `--shape`), with the
  Wyart–Cates viscosity and Richards' contact dynamics, cornstarch parameters of Richards et al. with their solvent
  (6 mPa s), h = 1.25 mm, with ℓ = 0 and ℓ = 2 mm. The same settings as the sphere result, so only the shape differs.
  Axisymmetry represents a vertical cylinder exactly; the planar lattice Boltzmann and particle codes cannot (their
  "cylinder" lies horizontally). Caveats: the rods give only ~3 cycles (±10 %), no grid check for the shapes yet, and
  the rod's buoyancy change while it pierces the free surface is not modelled.
- At von Kann's cylinder size (radius 0.75 cm, 20 g, finer grid h = 0.625 mm) the same pattern: sphere 3.4 Hz, flat
  cylinder 3.75 Hz, long rod 2.3 Hz (rod/sphere 0.66), with less regular traces (±15 %). Details:
  [`docs/shape-study.md`](docs/shape-study.md).

**Stop-go near the container bottom.** Close to the bottom, von Kann's ball stops abruptly ~1 cm above it,
re-accelerates and stops again (2–3 cycles). Their explanation: the layer under the ball is compressed until a jammed
network bridges ball and bottom, which then relaxes as fluid seeps through the grains. We added a container bottom to
two models. Details: [`docs/stop-go-near-bottom.md`](docs/stop-go-near-bottom.md).

*Continuum, finite volume* (axisymmetric sphere, φ = 0.46, 50 g, ℓ = 2 mm; the grey floor rises towards the ball in the
ball frame). After the bulk oscillation, the ball brakes once, abruptly, when a jammed layer bridges ball and floor,
and then only creeps (~0.005–0.02 m/s). The brake happens at a gap of ~0.3–0.4 cm here (φ = 0.46, where the bulk speed is only ~0.03 m/s) and ~1.3 cm at φ = 0.455;
without ℓ it is ~1.2–1.5 cm for both (von Kann: ~1 cm). The first stop is reproduced; the repeated "go" is not, because
the jammed layer carries the ball's weight and never releases (φ is fixed in this model). Small regular spikes during
the creep are numerical (the floor crossing grid cells).
([MP4](docs/animations/fv_ell2_bot_phi0.460_mu0.05.mp4); φ = 0.455, no bulk oscillation:
[MP4](docs/animations/fv_ell2_bot_phi0.455_mu0.05.mp4); without ℓ:
[φ = 0.46](docs/animations/fv_bot2_es6_phi0.460_mu0.05.mp4), [φ = 0.455](docs/animations/fv_bot2_es6_phi0.455_mu0.05.mp4))

![Finite-volume ball approaching the container bottom: one abrupt brake, then creep](docs/animations/preview/fv_bottom.gif)

*Particles, LBM–DEM* (walls at bottom and top, 2168 disks, φ = 0.80, friction μ = 1 left, μ = 0 right). With friction
the intruder stops repeatedly above the wall and restarts, while a frictional contact network (red) bridges it to the
wall; without friction it slows smoothly and hits the wall. Over 11 frictional runs: first stop ~1.2 intruder diameters
above the wall, 1–7 restarts. Qualitative only (2D, small box, dense intruder). Details:
[`docs/lbm-dem-stopgo.md`](docs/lbm-dem-stopgo.md).
([MP4](docs/animations/dem_stopgo_W_p80_mu1_S10_vs_W_p80_mu0_S10.mp4); more:
[single run](docs/animations/dem_stopgo_W_p80_mu1_S10.mp4),
[light intruder](docs/animations/dem_stopgo_W_p80_mu1_S10_rho10.mp4),
[heavy vs light](docs/animations/dem_stopgo_rho1000_vs_rho10.mp4))

![LBM-DEM intruder approaching a bottom wall, with and without friction](docs/animations/preview/dem_stopgo.gif)

Together: the first stop needs only shear jamming of the squeezed gap (the continuum gets it); the repeated stop-go
needs a jammed bridge that can give way under load, which the frictional particles do and the continuum WC model cannot.

## Setup

Dependencies are managed with [uv](https://docs.astral.sh/uv/).

```sh
uv sync                                                        # create .venv from uv.lock
uv run python experiments/wyart-cates/oscillations/kann_richards.py
uv add <package>                                               # add a dependency
```

The LBM codes use the GPU through Taichi (Vulkan). Each experiment folder has a README with its files and run commands.

## Experiments (`experiments/wyart-cates/`)

| Folder | What | Write-up |
|---|---|---|
| [`0d/`](experiments/wyart-cates/0d/) | Fig. 1 and 2 of Wyart–Cates (2014) from the algebraic equations, plus an HTML animation | — |
| [`1d/`](experiments/wyart-cates/1d/) | Sheared gap between two walls, compared with Hermes et al. (2016), Fig. 5 | — |
| [`oscillations/`](experiments/wyart-cates/oscillations/) | 0D ball model (Richards type) and the stability map of steady settling | — |
| [`2d-fv/`](experiments/wyart-cates/2d-fv/) | Continuum WC model around a settling ball, finite volume (axisymmetric or planar) | [`overnight-results.md`](docs/overnight-results.md) |
| [`2d-fem/`](experiments/wyart-cates/2d-fem/) | Same model with body-fitted finite elements, as a cross-check of the FV solver | [`fem-continuum.md`](docs/fem-continuum.md) |
| [`2d-lbm/`](experiments/wyart-cates/2d-lbm/) | Surrogate LBM: WC viscosity in the collision operator, settling cylinder | [`lbm-feasibility.md`](docs/lbm-feasibility.md) |
| [`2d-lbm-dem/`](experiments/wyart-cates/2d-lbm-dem/) | Resolved particles: LBM fluid and frictional DEM disks, heavy intruder | [`lbm-dem-poc.md`](docs/lbm-dem-poc.md) |

Curated figures with checked captions are in the `pinned/` directories of `2d-fv/`, `2d-lbm/` and `2d-lbm-dem/`.

## Docs

- [`methods-for-ball-oscillations.md`](docs/methods-for-ball-oscillations.md): literature check of which numerical methods could work
- [`overnight-results.md`](docs/overnight-results.md): results of all three methods side by side
- [`presentation-qa.md`](docs/presentation-qa.md): expected questions and answers for the presentation
- [`stop-go-near-bottom.md`](docs/stop-go-near-bottom.md): stop-go near the container bottom, continuum vs particles
- [`shape-study.md`](docs/shape-study.md): sphere vs flat cylinder vs rod (von Kann's cylinder)
- [`lbm-dem-stopgo.md`](docs/lbm-dem-stopgo.md): LBM–DEM with a bottom wall
