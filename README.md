# hydrohomies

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

**Continuum, finite volume.** Axisymmetric sphere, φ = 0.46, 50 g ball, 6 cm container. Stop-go cycle at about 3.8 Hz.
Colour is the frictional fraction f, and the cyan contour marks jammed regions. A frictional band grows from the ball
to the wall and brakes the ball, then it relaxes.
([MP4](docs/animations/fv_anim_es6_h1.25_phi0.460_mu0.05.mp4))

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
