# 2D LBM–DEM proof of concept: a heavy disk settling through a dense frictional suspension

Question: does a heavy intruder settling under a constant weight through a dense 2D suspension of
frictional disks oscillate around its terminal velocity (as a ball in cornstarch does,
von Kann et al., PRE 87, 042301 (2013)), and do the oscillations need friction?

Write-up with results: [`docs/lbm-dem-poc.md`](../../../docs/lbm-dem-poc.md).
Second question (stop-go cycles near the container bottom, von Kann Sec. V), with a wall mode
(`simulate_intruder.py --walls`): [`docs/lbm-dem-stopgo.md`](../../../docs/lbm-dem-stopgo.md).

Result in one line: with friction (mu = 1) and near the frictional shear-jamming area fraction of this setup
(phi = 0.80-0.82), a heavy intruder (rho = 1000 rho_f) shows sustained velocity oscillations
(peak-to-trough ~70 % of the mean at phi = 0.80, stop-go at phi = 0.81-0.82; period ~250-470 t0);
with mu = 0, or at phi = 0.78, it settles steadily. 2D, small periodic box: qualitative only.

## Files

| File | What |
|---|---|
| `lbmdem.py` | Core (module, not a script): D2Q9 LBM (numba, CPU), PSM fluid–disk coupling, critical-load DEM (repulsion, lubrication, contact, Coulomb friction), packing generator, `Sim` driver. |
| `lbm_gpu.py` | Same fluid part as Taichi kernels on the GPU (Vulkan), used by `Sim(backend="gpu")`. The DEM stays on the CPU. |
| `validate_single_disk.py` | One disk settling in pure fluid vs the Hasimoto drag of a periodic array; 3 resolutions. Out: `validate_single_disk.json`. |
| `estimate_jamming.py` | DEM-only isotropic compression: jamming area fraction for mu = 0 and mu = 1. Out: `estimate_jamming.json`. |
| `simulate_intruder.py` | Main experiment, one run per call (CLI options). Out: `runs/<tag>.json`, `runs/<tag>_final.npz` (+ `_frames.npz` with `--frame-every`). `--walls`: no-slip walls at the bottom and top (x periodic), no body force, extra wall records. |
| `validate_walls.py` | Wall mode checks: Poiseuille flow (GPU and CPU kernels), closed box at rest, one disk pushed toward the wall vs lubrication theory. Out: `validate_walls.json`. |
| `run_stopgo.sh` | The wall-mode runs behind `docs/lbm-dem-stopgo.md`. |
| `plot_stopgo.py` | Stop detection and figures for the wall runs. Out: `stopgo_analysis.json`, `fig_stopgo_*.png`. |
| `animate_stopgo.py` | MP4 of wall runs (fixed lab view of the whole box, contacts in red, speed and gap below). Out: `docs/animations/dem_stopgo_*.mp4`. |
| `animate_intruder.py` | MP4 of periodic runs (view follows the intruder). |
| `run_all.sh` | The sequence of runs used for the write-up. |
| `plot_intruder.py` | Analysis of all runs. Out: `analysis.json` (one row per run: mean speed, fluctuations, peaks/period, contact fractions, Mach/Re/Stokes), `fig_*.png`. |

Figures: `fig_validation.png` (single disk, jamming), `fig_flow_curve.png` (mean intruder speed vs load for
phi = 0.78/0.80/0.82, mu = 1/0), `fig_series_*.png` (speed and contact fraction vs time),
`fig_spectra_heavy.png`, `fig_cycle_*.png` (speed vs contact fraction, cross-correlation),
`fig_snapshot_heavy_p80_mu1_S10.png` (final configuration, contacts in red).

Run tags: `cal_p<phi>_mu<mu>_S<load>` light intruder (rho = 4), `heavy_*` rho = 1000 (or `_rho100`),
`sens_*` parameter checks, `fr1e-3_*` scaling check, `W_*` wall mode (bottom wall).

## Run

```sh
export NUMBA_NUM_THREADS=8 OMP_NUM_THREADS=8
uv run validate_single_disk.py
uv run estimate_jamming.py
bash run_all.sh            # several hours in total; one run at a time
uv run plot_intruder.py
uv run validate_walls.py   # wall mode, ~5 min
bash run_stopgo.sh         # wall runs, 10-40 min each
uv run plot_stopgo.py
```

Needs `numba`, `taichi` (GPU through Vulkan; pass `--backend cpu` to `simulate_intruder.py` to run without a GPU, ~5x slower).
