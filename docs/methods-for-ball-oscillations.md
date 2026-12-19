# Computational methods for the settling-ball oscillations

Question: which numerical method is the best candidate to simulate a ball settling in a dense
shear-thickening (cornstarch) suspension and reproduce the bulk velocity oscillations of
von Kann et al. (PRE 87, 042301, 2013)?

Written 2026-12-14 from a literature check. Claims marked *(assessment)* are our own reasoning, not taken from a source.

## Conclusion

No published simulation reproduces the settling oscillations, with any method. So either route is new work.

1. **Reproduce the oscillations: a continuum finite-volume or finite-element model.**
   Solve the time-dependent Wyart–Cates model (Richards et al. 2019, Eq. 11) axisymmetrically
   around a rigid ball that has inertia. This tests the mechanism directly, and it reaches the real
   geometry (a ball of centimetres in a container of about 10 cm).
2. **Particle simulation: lattice Boltzmann fluid coupled to DEM particles (LBM–DEM).**
   This is the only particle method that has been used for a ball in a dense frictional suspension.
   It reaches only small systems (a ball of 3–4.5 particle radii) for short times.
   Use it afterwards, to check the microscopic picture behind the continuum result.

## Why this needs a fluid solver

The oscillations of Richards et al. need two conditions:
- an S-shaped (backward-bending) flow curve, thus phi_DST < phi < phi_m;
- epsilon = t_c / t_i below about 2e-5, where t_c is the time of contact formation and t_i is the time of the slow inertia (here: the ball).

A settling ball also pushes fluid: the fluid must flow back up around the ball.
Pore pressure and dilatancy are then important. The stop-go cycles near the bottom (von Kann Eqs. 11–12)
come from the squeeze-out and compaction of the layer below the ball.
A method without a real fluid flow cannot represent this.

A literal particle copy of the experiment is not possible: grains of 5–20 µm, a ball of 1.6–4 cm and a
container of 12 × 12 × 30 cm give about 10^12 particles.

## The candidates

| Method | Demonstrated in a source | Problem for this case | Verdict |
|---|---|---|---|
| Continuum, two-phase material point method (Baumgarten & Kamrin 2019) | Cornstarch with solid objects: jamming fronts in annular shear; rod impact (matches Waitukaitis & Jaeger 2012, with added mass); rod intrusion at constant speed (matches Han et al. 2016); a wheel that runs on oobleck. Axisymmetric grids with 1 mm cells, for example 100 × 120. | Their Eq. 8 changes the steady f̂_m(phi) so that the model gives the *time-averaged* behaviour of chaotic flows. Time-accurate behaviour, "through a fabric tensor contribution", is future work. The cornstarch fit thus removes the S-shaped instability that the oscillations need. Known numerical artefacts: "kinematic locking" and the "ringing instability". No public code. | Shows that a continuum model works in this geometry. Not usable as published. |
| Continuum finite-volume or finite-element: time-dependent Wyart–Cates + rigid ball | Chacko et al. 2018 (Richards ref. [16]): Wyart–Cates plus particle migration gives unsteady, inhomogeneous flow (dynamic vorticity banding). Richards et al. 2019: Eq. 11 gives the oscillations with the inertia of a rheometer plate. | Not done for a ball. Near jamming the viscosity changes by 10^3–10^6 in the domain: implicit time steps are necessary, as in `experiments/wyart-cates/1d/`. | **Best candidate to reproduce the oscillations** |
| Lattice Boltzmann + DEM (Pradipto & Hayakawa) | 3D, with lubrication corrections, friction (mu = 1) and a free surface. DST in a sheared box (Soft Matter 2020, N = 450). A ball that falls on the suspension rebounds, then sinks (Phys. Rev. Fluids 2021, N = 2000, ball radius 4.5 particle radii, ball density 4 rho_f). | Runs with N = 1200 "due to the limitation of our computational resources"; a later paper calls the simulation "expensive". The rebound needs phi ≥ 0.54, which "might be a little higher" than in the experiment. The sheared-box paper misses dilatancy (incompressible fluid). Lubrication below the lattice spacing must be added by hand (corrections of the Nguyen–Ladd type). No oscillations during sinking are reported. The code is not public. | **Best particle candidate** |
| Lubrication-only DEM (Seto/Mari critical load model, LF-DEM) | The reference particle model for DST (Seto et al. 2013, Mari et al. 2014). | The background fluid follows an imposed uniform shear. Thus there is no backflow around the ball and no pore pressure. | Only to calibrate a flow curve in a sheared box |
| Unresolved CFD-DEM (finite-volume fluid averaged over cells, with DEM) | Standard method for fluid-saturated granular flow, also with pore pressure from dilation and compaction (arXiv:2508.00786). | The standard method "fails to detect subtle yet crucial volumetric changes in very dense granular systems" (arXiv:2506.09517). It has no lubrication, the key ingredient of DST: this must be added as pair forces. | Possible, but risky at DST packing fractions |
| Dissipative particle dynamics, Stokesian dynamics, resolved immersed boundary | DPD with lubrication terms has been used for DST (Jamali group). Stokesian dynamics is the reference for hydrodynamic interactions. | None of them has been used for an object in a dense suspension. Stokesian dynamics and resolved immersed-boundary methods cost much more per particle than LBM–DEM. | Not recommended |

## Why the continuum route comes first

- **It tests the mechanism.** The S-shape and epsilon are explicit in the model.
  Richards et al. give the cornstarch parameters (sigma*, phi_m, phi_rcp, beta, gamma_0, t_r).
  Thus it is cheap to put the model in the unstable range.
- **It reaches the real geometry.** Baumgarten & Kamrin used 1 mm cells for rods and containers of centimetres.
  The particle method reaches only a ball of 3–4.5 particle radii.
- **It continues the existing code.** `experiments/wyart-cates/1d/` already has the implicit momentum step
  and the exact relaxation of f. An axisymmetric version with a moving ball is the next step.
- **Not lattice Boltzmann for the continuum version** *(assessment)*. In lattice Boltzmann the viscosity is
  fixed by the relaxation time of the collisions. Viscosity contrasts of 10^3 or more near jamming make it
  inaccurate or unstable. Implicit finite-volume or finite-element methods handle this contrast better.

## Where the particle route fits

Use LBM–DEM afterwards: does a jammed frictional region grow and collapse around the ball, as von Kann et al. suggest?
To show oscillations, a run must be 10–100 times longer than the published impact runs *(assessment)*.
There is no public code. The sheared-box paper acknowledges A. Ladd's LBM code `susp3d` and a DEM code of S. Takada.

## Suggested plan

1. **Calibrate.** Simulate a periodic sheared box with the particle model, read its flow curve, and fit
   sigma*, phi_m and phi_0. Compare with the curves of `experiments/wyart-cates/0d/` and `1d/`.
2. **Predict.** Put these values in `experiments/wyart-cates/oscillations/kann_richards.py` and in the
   epsilon criterion. This gives the ball density and phi that must oscillate, without blind parameter sweeps.
3. **Continuum simulation.** Axisymmetric finite-volume or finite-element solver: time-dependent Wyart–Cates
   (Richards Eq. 11) with a rigid ball. First in the bulk, then near the bottom (stop-go cycles).
4. **Particle check.** LBM–DEM with a ball of about 10 particle radii, at the parameters of step 2.

## Open points and risks

- **Only cornstarch oscillated.** von Kann et al. (Sec. VI) saw no oscillations with glass beads,
  polystyrene or quartz flour. A model of ideal frictional spheres can thus fail.
  But Richards et al. found oscillations with silica when epsilon was small enough: epsilon, not the chemistry of cornstarch, can be the cause.
- **The relaxation time t_r** (time-based contact relaxation, possibly adhesion) is not in the standard particle model.
  It changes the period and the shape of the oscillations, not whether they exist.
- **The phi window is narrow** (phi_DST < phi < phi_m, about 0.01 wide). Small systems fluctuate a lot.
- **Partly read sources.** The lubrication formulas and costs of Pradipto & Hayakawa are in parts that we did not read in full.
  We did not find the DPD paper of Boromand et al. (2018) itself.
  We did not check whether current LAMMPS or waLBerla support the critical load model.

## Sources

Read directly:
- Baumgarten & Kamrin, "A general constitutive model for dense, fine particle suspensions validated in many geometries", PNAS 116, 20828 (2019). https://arxiv.org/abs/1905.09779 (pages 4–10 read)
- Pradipto & Hayakawa, "Impact-induced hardening in dense frictional suspensions", Phys. Rev. Fluids 6, 033301 (2021). https://arxiv.org/abs/2005.02719
- Pradipto & Hayakawa, "Effective viscosity and elasticity in dense suspensions under impact: Toward a modeling of walking on suspensions". https://arxiv.org/abs/2205.13822
- Pradipto & Hayakawa, "Simulation of dense non-Brownian suspensions with the lattice Boltzmann method: Shear jammed and fragile states", Soft Matter 16, 945 (2020). https://arxiv.org/abs/1904.02929
- Richards et al., PRL 123, 038004 (2019), https://doi.org/10.1103/PhysRevLett.123.038004 ; von Kann et al., PRE 87, 042301 (2013), https://doi.org/10.1103/PhysRevE.87.042301 ; Wyart & Cates, PRL 112, 098302 (2014), https://doi.org/10.1103/PhysRevLett.112.098302

From search results (abstracts and excerpts only):
- Baumgarten & Kamrin, "A general fluid–sediment mixture model and constitutive theory validated in many flow regimes", J. Fluid Mech. 861, 721 (2019). https://www.cambridge.org/core/journals/journal-of-fluid-mechanics/article/general-fluidsediment-mixture-model-and-constitutive-theory-validated-in-many-flow-regimes/375C769ECCC2A508F7167E6DD32C0A5E
- Chacko, Mari, Cates & Fielding, "Dynamic vorticity banding in discontinuously shear thickening suspensions", PRL 121, 108003 (2018). https://arxiv.org/abs/1802.10586
- Seto, Mari, Morris & Denn, PRL 111, 218301 (2013). https://arxiv.org/abs/1306.5985
- Mari, Seto, Morris & Denn, "Shear thickening, frictionless and frictional rheologies in non-Brownian suspensions" (2014). https://arxiv.org/abs/1403.6793
- Lubrication corrections in discretised fluid simulations (Nguyen–Ladd type). https://arxiv.org/abs/1308.6482
- CFD-DEM: dilatancy and pore pressure in saturated granular assemblies. https://arxiv.org/abs/2508.00786
- Limits of unresolved CFD-DEM in very dense granular systems. https://arxiv.org/abs/2506.09517
- Jamali, Boromand & Maia, DPD with lubrication for DST, APS March Meeting 2015. https://archive.aps.org/mar/2015/d50/9
- Darcy–Reynolds dilatancy and jamming fronts in cornstarch impact. https://arxiv.org/abs/1709.01133
