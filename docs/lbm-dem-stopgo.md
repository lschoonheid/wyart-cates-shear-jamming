# LBM–DEM with a container bottom: stop-go cycles near the wall?

Written 2026-12-14. Code: `experiments/wyart-cates/2d-lbm-dem/` (wall mode of `simulate_intruder.py`; README there).
Companion of [`lbm-dem-poc.md`](lbm-dem-poc.md) (bulk, periodic box) and [`stop-go-near-bottom.md`](stop-go-near-bottom.md)
(the question and the continuum test). All numbers come from `validate_walls.json`, `stopgo_analysis.json` and
`runs/W_*.json` in that folder. The figures `fig_stopgo_*.png` are there too. Runs: `run_stopgo.sh`.

## Summary

- **Question.** Von Kann et al. (PRE 87, 042301, Sec. V) see a ball settling in cornstarch stop abruptly 1 to a few cm
  above the bottom, re-accelerate and stop again (2–3 cycles for a 4 cm ball, up to 7 for a 1.5 cm flat cylinder).
  Their picture: the layer under the object compacts until a jammed network bridges object and bottom; the network
  relaxes by Darcy seepage; the object moves again. Our LBM–DEM has compaction and seepage built in. Does it give
  stop-go near a wall, and does that need friction?
- **Built.** A wall mode (`--walls`): no-slip walls at the bottom and top (halfway bounce-back on GPU and CPU), x stays
  periodic. Disk–wall contacts use the same law as disk–disk contacts (repulsion, lubrication, contact, Coulomb
  friction), with the wall as a flat body. No body force and no frame correction. Suspension disks are density-matched;
  only the intruder has a weight W, and the bottom wall carries it in the end. Box 80 a × 160 a (2168 disks); the
  intruder (R = 8 a, D = 16 a) starts with its centre 3 D below the top, so it falls 104 a (6.5 D) to the bottom.
  Validated: Poiseuille flow, a closed box at rest, and a disk approaching the wall against lubrication theory.
- **Yes, with friction; no without.** In all 11 frictional runs (μ = 1, φ = 0.78–0.80) the intruder comes to a
  **full stop well above the bottom** (first stop at gap 1.8–31 a = 0.1–1.9 D). The stop happens when a red
  frictional contact network fans out from the intruder to the bottom wall. The bottom wall under the intruder then
  carries 1–6 W (overshoot from deceleration). The intruder then **re-accelerates** to 0.3–1.9 × its approach speed,
  and stops again lower down. In 9 of the 11 runs it ends arrested on about **one disk layer** (gap 1.6–2.6 a)
  for > 1000 t0. Five runs end on the wall: three after such a long arrest, when the layer creeps out (seed2, stiff,
  S = 3), and two after short ones (ρ = 100, lubrication × 4).
  Restarts before the final arrest: 1 to 7 per run (median 3), so 2–8 stops. All 3 **frictionless runs (μ = 0)
  approach monotonically**. The speed falls only in the last ~2–5 a, and the intruder squeezes the disks aside and
  hits the wall (gap ≈ 0), with no stop above it. This holds at the same load and at the same approach speed.
- **The stops are wall-induced.** In the periodic bulk runs with the same parameters, the 5-t0-averaged speed never
  falls below 0.18 of the mean (ρ = 4 to 1000, 750–6000 t0). Near the wall it falls to 0 (often slightly negative).
- **Not inertial bouncing.** A nearly neutrally buoyant intruder (ρ = 10 ρ_f; S fixed) gives the same picture:
  4 stops (3 restarts) at 30, 12, 7 and 1.9 a. ρ = 100 gives 8 stops. ρ = 1000 gives 2–5. Contacts 4× stiffer do not
  shorten the cycle. Only the final arrest of the ρ = 1000 intruder shows contact-spring ringing (period ~45 t0).
- **Load.** S = 3 → first stop at 21 a (1.3 D), 4 restarts. S = 10 → 5–30 a (two packings), 1 restart. S = 30 →
  3.7 a (0.23 D), 3 short restarts (32–38 t0). A heavier load pushes the first stop closer to the bottom and
  shortens the stops. Packing-to-packing scatter is large, though: 5 a vs 30 a for the same S = 10.
- **Seepage.** A less permeable packing (hydrodynamic radius shrink 0.1 a instead of 0.2 a) gives 4 restarts. A
  more permeable one (0.3 a) gives no stop-go: the intruder runs to 1.8 a and arrests. A 4× stronger lubrication
  (the correct 2D squeeze-flow prefactor, see validation) gives 4 restarts with longer stops (90–350 t0). So
  hindering fluid drainage favours stop-go. Stop durations (16–350 t0) show no clean dependence on permeability:
  we could not show that the relaxation time is set by seepage.
- **Caveats.** 2D disks, so permeability is set by the artificial hydrodynamic shrink. The box is small (80 a wide, 5 D),
  and in the frictional runs the wall is felt from ≈ 3 D, so there is no clean bulk stretch. There is one run per
  condition (two for the main case), with large scatter. Contact overlaps reach 0.1–0.3 a at impacts. The lubrication
  prefactor in `lbmdem.py` is 4× below 2D theory (kept for consistency; checked with `--lub-mult 4`). Qualitative only.

## What was built

| Part | Change | Where |
|---|---|---|
| Fluid walls | halfway bounce-back at y = −1/2 and ny − 1/2 (populations leaving the domain return reversed to the same node); x periodic. Compile-time switch in the Taichi kernel (`ti.static`), so the periodic kernel is unchanged | `lbm_gpu.py`, `lbmdem.collide_stream` |
| PSM mapping | disk nodes behind a wall are not mapped (no vertical wrapping) | `map_disks`, `_map_one`, `gather_forces` |
| DEM walls | each disk–wall pair: repulsion F_R (2r/a) e^{−h/λ}, lubrication with R* = r (wall at rest, implicit), spring–dashpot contact, tangential spring with Coulomb limit μ k_n(−h) and rolling torque; per-disk wall spring history `Sim.wt` | `dem_substeps` |
| No vertical images | pair search and pair forces use no y minimum image; positions not wrapped in y | `build_pairs(ly_img)`, `dem_substeps` |
| Body force | frame `"walls"`: no uniform body force, no momentum feedback; the intruder alone has −W | `Sim._body_force_density` |
| Packing | soft-disk relaxation with wall repulsion, intruder at a given height | `make_packing(walls=True, y_int=)` |
| Records | gap intruder–bottom; bottom-wall force on all disks / on disks with abs(x − x_int) < 2R / on the intruder; top-wall force; disks touching the wall; area fraction below the intruder; touching-contact path intruder→bottom ("bridge"); fluid-mass drift | `simulate_intruder.py --walls` |
| Options | `--walls --y0 --shrink --lub-mult --rest-stop` (stop when the intruder has moved < 0.05 a in that many steps with gap < 3 a) | `simulate_intruder.py` |
| Analysis | stop detection, dips, contacts below the intruder from the frames; figures | `plot_stopgo.py` |
| Animation | fixed lab view of the full box with walls, contacts in red, speed/gap/wall-force time series | `animate_stopgo.py` |

The periodic mode is unchanged. A 20 000-step periodic run reproduces the old `cal_p78_mu1_S3` mean speed to 1e-6
relative, and the CPU path still runs. Cost: 440–600 LBM steps/s per run with 4–8 runs sharing the GPU (DEM serial,
1 core each). One wall run (2–6·10⁵ steps) takes 7–20 min.

Parameters as in the bulk study: a = 4 nodes, F_R = 5e-3 (t0 = 133 steps), λ = 0.02 a, h_min = 0.01 a, h_c = 0.5 a,
k_n = 2000 F_R/a, μ = 1 or 0, hydrodynamic radius r − 0.2 a. Load S = W/(2R)/σ*; ρ = intruder density / fluid
density (sets the mass only). Speeds are in a/t0, lab frame.

## Validation (`validate_walls.py`, `validate_walls.json`)

1. **Poiseuille flow** between the walls (body force along x, 4 × 32 nodes). With the walls at y = −1/2 and
   ny − 1/2: max error of the profile 0.03 % on the CPU (f64), 0.65 % on the GPU (f32). No flow through the walls
   (max abs(u_y) = 7e-8 against u_max = 7.7e-4). Fluid mass drift: 2e-12 (CPU), 8e-6 in 40 000 steps (GPU).
2. **Closed box with a vertical body force:** the fluid stays at rest (mean u_y = 1.6e-6 for b = 1e-5, max abs(u) =
   2.5e-6). The density difference bottom–top is −0.00188 vs −0.00189 hydrostatic. GPU mass drift is 1.4e-4 in
   20 000 steps. This is f32 rounding of the populations (stored as f − w_i), since the CPU kernel conserves mass
   exactly. In the production runs the fluid mass drifts by 0.04–0.25 % over the run (uniform; it shifts the
   pressure level, not the flow).
3. **One disk (R = 32 nodes) pushed toward the bottom wall** at Re < 0.6. Drag coefficient K = W/(ηU) against
   the gap h:

   | h / a | K measured | K 2D lubrication theory 3√2π (R/h)^{3/2} | K expected from the model |
   |---|---|---|---|
   | 6 | 33.7 | 20.5 | (far field, theory not valid) |
   | 2 | 114 | 107 | 89 |
   | 1 | 249 | 302 | 221 |
   | 0.5 | 504 | 853 | 496 |
   | 0.25 | 1276 | 2446 | 1367 |
   | 0.125 | 2788 | 6852 | 3069 |
   | 0.063 | 6795 | 19155 | 6731 |

   "Expected from the model": LBM drag of the hydrodynamic disk (radius R − 0.8, gap h + 0.8) from the same 2D
   lubrication formula, plus the analytic term C_LUB[(R/h)^{3/2} − (R/h_c)^{3/2}] for h < h_c. The measured drag
   follows it within 3–10 %. So the walls, the LBM near field and the analytic correction behave as designed.
   The disk comes to rest on the repulsion at h = 0.014 a (W = 0.04) without instability.
   **Finding:** the model's near-wall (and near-contact) lubrication is 1.7–2.8× weaker than 2D theory for
   h ≤ 0.5 a. There are two reasons: the shrunken hydrodynamic radius, and `C_LUB = 3π/(2√2)`, which is 1/4 of the
   2D squeeze-flow value 3√2π (Reynolds equation for a cylinder approaching a plane or another cylinder, with R*).
   The LBM-resolved drag at h ≥ h_c follows 3√2π, which confirms the theory value. I left `C_LUB` unchanged
   (consistency with the bulk runs) and added `--lub-mult` (`Sim(c_lub_mult=...)`); run `W_p80_mu1_S10_lub4` uses
   the theory value.

## Results

Definitions (`plot_stopgo.py`). U is smoothed over 5 t0. U_ref is the median U while 2 D < gap < 4 D (the approach
speed). A **stop** starts when U drops below 0.1 U_ref after having exceeded 0.3 U_ref. It ends (a **restart**) when U
exceeds 0.3 U_ref again. Stops with gap < 2 D count as "near the bottom". The final arrest lasts until the end of the
run, which is ≥ 1100 t0 later because of the `--rest-stop` criterion, so its duration is a lower bound.

All runs: ρ = 1000 unless noted, box 80 a × 160 a, start 104 a above the bottom.

| run (W_…) | U_ref (a/t0) | first stop: gap a (D) | restarts | gaps of the restarted stops (a) | their durations (t0) | peak U after / U_ref | end |
|---|---|---|---|---|---|---|---|
| p80_mu0_S10 | 0.455 | none above the wall | 0 | – | – | – | hits wall (gap −0.07 a) at 235 t0 |
| p80_mu0_S3 | 0.128 | none | 0 | – | – | – | hits wall |
| p78_mu0_S3 | 0.212 | none | 0 | – | – | – | hits wall |
| p80_mu1_S10 | 0.064 | 29.7 (1.85) | 1 | 29.7 (and a dip to 0.11 U_ref at 6.5) | 74 | 1.43 | arrested at 2.3 a |
| p80_mu1_S10_seed2 | 0.096 | 5.1 (0.32) | 1 | 5.1 | 214 | 0.32 | arrest at 2.2 a, later creeps to the wall |
| p80_mu1_S10_rho10 | 0.069 | 30.5 (1.90) | 3 | 30.5, 12.0, 6.8 | 65, 16, 23 | 1.7–1.85 | arrested at 1.9 a |
| p80_mu1_S10_rho100 | 0.055 | 25.1 (1.57) | 7 | 25.1, 19.3, 18.3, 4.3, 3.6, 2.6, 0.6 | 16–52 | 0.46–1.33 | reaches the wall |
| p80_mu1_S10_stiff (k_n × 4, h_min / 4) | 0.124 | 10.3 (0.64) | 1 | 10.3 | 81 | 0.55 | arrest at 2.6 a, later creeps to the wall |
| p80_mu1_S10_lub4 (lubrication × 4) | 0.066 | 19.8 (1.24) | 4 | 19.8, 5.3, 4.1, 2.5 | 91, 94, 186, 350 | 0.37–0.79 | reaches the wall |
| p80_mu1_S10_shrink0.1 (less permeable) | 0.040 | 21.1 (1.32) | 4 | 21.1, 4.2, 3.2, 1.5 | 80, 50, 85, 56 | 0.50–1.42 | arrested at 1.7 a |
| p80_mu1_S10_shrink0.3 (more permeable) | 0.150 | 1.8 (0.11) | 1 | 1.8 | 116 | 0.32 | arrested at 2.2 a |
| p80_mu1_S3 | 0.054 | 20.6 (1.29) | 4 | 20.6, 5.9, 4.7, 2.4 | 131, 110, 199, 2636 | 0.33–0.64 | reaches the wall after the 2636-t0 arrest |
| p80_mu1_S30 | 0.090 | 3.7 (0.23) | 3 | 3.7, 2.7, 1.2 | 32, 34, 38 | 0.37–0.80 | arrested at 1.2 a |
| p78_mu1_S3 | 0.107 | 11.1 (0.69) | 1 | 11.1 | 123 | 0.42 | arrested at 4.1 → 1.9 a |

Figures: `fig_stopgo_compare.png` (U/U_ref against gap and gap against time; key runs, μ = 0 dashed);
`fig_stopgo_W_<tag>.png` per run (speed, log gap, DEM wall forces, area fraction and touching contacts below the
intruder).
Animations (`docs/animations/`):
- `dem_stopgo_W_p80_mu1_S10.mp4`: whole run, μ = 1.
- `dem_stopgo_W_p80_mu1_S10_vs_W_p80_mu0_S10.mp4`: from gap 2.5 D, friction on/off at the same load.
- `dem_stopgo_W_p80_mu1_S10_rho10.mp4`: the light intruder.
- `dem_stopgo_rho1000_vs_rho10.mp4`: side by side.

### 1. Friction is necessary

With μ = 0 the speed stays at 0.8–1.0 U_ref down to a gap of a few a. It then drops to zero within ~2 a, when the
intruder pushes the last disks sideways and touches the wall (DEM wall force spike 13–20 W at impact, then 1.0 W).
There is no stop above the wall in any of the three runs (φ = 0.78/0.80, S = 3/10, U_ref = 0.13–0.46). With μ = 1 the
intruder stops, at the same load (S = 10, `vs` animation) and at a lower or comparable approach speed (S = 3).
The first stop is 1.8–31 a above the wall, and later it is arrested on a layer of disks.
The frictionless runs are faster, but `W_p80_mu0_S3` (U_ref = 0.13) is slower than three frictional runs that
stop (`stiff` 0.12, `shrink0.3` 0.15, `p78_mu1_S3` 0.11). Speed alone does not explain the difference.

### 2. What a stop looks like

In the frames (`dem_stopgo_W_p80_mu1_S10.mp4` near t = 920 t0) a dense fan of touching (frictional) contacts runs
from the lower half of the intruder to the bottom wall, about 30 a away. The disks below it stop moving. The DEM
force of the bottom wall on the disks under the intruder rises from ≈ 1 W to 2.1 W (net wall force 3.5 W: the heavy
intruder is being decelerated). The number of touching contacts per a² in the column under the intruder at the
start of the first stop is 1.3–1.4× its approach value (e.g. 0.20 vs 0.14 for `W_p80_mu1_S10`). The network then
relaxes and the intruder re-accelerates, typically within 20–200 t0. Later stops occur at 2–7 a, where only 1–3 disk
layers remain. The measured area fraction below the intruder does not rise before a stop: in 2D the wall layering
lowers it. So we see a jammed frictional network bridging intruder and bottom, but not von Kann's compaction
signature as a φ increase.

### 3. Mass, contact stiffness, permeability, lubrication

- **Mass (inertia):** ρ = 10 / 100 / 1000 → 3 / 7 / 1 restarts at S = 10 (1 in the second ρ = 1000 packing).
  Restart peaks reach 1.7–1.85 U_ref for ρ = 10. Stop durations: 16–65 t0 (ρ = 10), 16–52 t0 (ρ = 100),
  74–214 t0 (ρ = 1000). Stop-go is therefore not an inertial bounce of a heavy intruder; if anything, the light
  intruder cycles more. This agrees with von Kann, who see stop-go even at a 23 % density contrast.
  The ρ = 1000 runs do show a damped ringing in the final arrest (period ≈ 45 t0, wall force 0–3 W, slightly
  negative U). That is the contact spring (k = m(2π/T)² ≈ 3.5 ≈ k_n), an artefact of the heavy mass on soft contacts.
  It is not counted as cycles (U does not exceed 0.3 U_ref).
- **Contact stiffness × 4** (`stiff`): first stop at 10.3 a, one restart after 81 t0; the cycle is not shortened.
- **Permeability** (hydrodynamic shrink 0.1 / 0.2 / 0.3 a): 4 / 1 (two packings: 1 and 1) / 1 restarts. The first stop is at
  21 / 5–30 / 1.8 a. The bulk speed rises with permeability (U_ref 0.040 / 0.06–0.10 / 0.150). Stop durations are
  50–85 / 74–214 / 116 t0, with no trend. A less permeable packing stops earlier and cycles more. A strongly
  permeable one barely cycles: the intruder drains the gap and runs into the last layer.
- **Lubrication × 4** (the correct 2D prefactor): 4 restarts, stops of 91–350 t0 at 20, 5.3, 4.1, 2.5 a, then it
  reaches the wall. Stronger squeeze-film resistance also favours stop-go and lengthens the stops.
- So hindered drainage (low permeability or strong lubrication) gives more and earlier stops, as in a Darcy picture.
  But the stop duration does not scale with permeability in these single runs. The relaxation time is set by the
  frictional network more than by seepage, or the scatter hides the dependence.

### 4. Load

At φ = 0.80, μ = 1, ρ = 1000:
- S = 3: first stop at 20.6 a (1.29 D), 4 restarts (durations 110–200 t0), then a 2636-t0 arrest at 2.4 a before
  breaking through to the wall.
- S = 10: first stop at 29.7 a and 5.1 a in the two packings (1.85 D, 0.32 D), 1 restart each.
- S = 30: first stop at 3.7 a (0.23 D), 3 short restarts (32–38 t0), arrest at 1.2 a.

Larger loads push the first stop closer to the bottom and shorten the stops. A heavier intruder needs a stronger
network to be held, and only a short layer provides one. Von Kann instead see more cycles and higher restart speeds
with more mass. Our number of cycles shows no clear trend with S, given the packing scatter.

### 5. Comparison with von Kann

| | von Kann (cornstarch, 3D) | LBM–DEM (2D, μ = 1) |
|---|---|---|
| first stop above the bottom | ~1 cm for a 4 cm ball (≈ 0.25 D), several cm for a 1.5 cm cylinder | 0.1–1.9 D (2–31 a), median ≈ 1.2 D |
| number of stop-go cycles | 2–3 (ball), up to 7 (cylinder) | 1–7 restarts (2–8 stops) |
| without friction / in non-cornstarch suspensions | absent | absent (μ = 0) |
| needs heavy object | no (seen at 23 % density excess) | no (ρ = 10 cycles) |
| final state | rests on the bottom | rests on one disk layer for ≥ 1000 t0, sometimes squeezed out |

We cannot convert the cycle time (16–350 t0) to seconds without a calibrated σ* and grain size, so von Kann's
κ ≈ 40 s⁻¹ cannot be compared.

## Caveats and open issues

- **2D.** Disks form layers and ordered patches near a flat wall, and the last layer is a single row of disks.
  Permeability is set by the artificial hydrodynamic shrink (0.2 a). In 2D, touching disks would otherwise seal the
  fluid in. The pore pressure is therefore model-dependent, and so is any seepage time.
- **Small box, short approach.** The box is 5 D wide and the intruder falls 6.5 D. In the frictional runs the bottom
  wall feels the intruder (wall force rising above zero) from gap ≈ 3 D on, so U_ref is already a wall-influenced speed.
  The x-periodic images of the intruder are 5 D apart. A wider and deeper box would separate bulk and wall effects
  better.
- **Statistics.** One run per condition, two for the main case. The two packings give the first stop at 30 a vs 5 a.
  The trends with load, permeability and lubrication come from single runs and the detection thresholds (0.1/0.3
  U_ref). The robust statements are the binary ones: every μ = 1 run stops above the wall, no μ = 0 run does, and
  ρ = 10 cycles too.
- **Model.** The lubrication prefactor is 4× below 2D theory (validation 3; one run with the theory value). There is no
  tangential lubrication. The heavy intruder at impact gives large overlaps (intruder–wall 0.55 a with μ = 0 at S = 10;
  disk overlaps ≤ 0.28 a at S = 30) and density spikes (max abs(ρ − 1) up to 0.5 at the μ = 0 impact; ≤ 0.07 in most
  μ = 1 runs). The f32 GPU fluid drifts in mass by ≤ 0.25 %.
- **"Final" arrests** are cut by the `--rest-stop` criterion (1100 t0 without motion). In 3 of the 9 runs with a long
  one-layer arrest, the layer eventually gave way (slow creep or breakthrough), so others might too in longer runs.
- **Not done:** a tau/viscosity variation (with F_R fixed it rescales t0 rather than the permeability), ensembles,
  a flat-bottomed (cylinder-like) intruder, which is von Kann's most cyclic case, and box-size checks.
