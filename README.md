# hydrohomies

## Setup

Dependencies are managed with [uv](https://docs.astral.sh/uv/).

```sh
uv sync                                                        # create .venv from uv.lock
uv run python experiments/wyart-cates/oscillations/kann_richards.py
uv add <package>                                               # add a dependency
```

## Wyart–Cates CFD experiments

- `experiments/wyart-cates/0d/` — figures 1 and 2 of the Wyart–Cates paper, from algebraic equations
- `experiments/wyart-cates/1d/` — one-dimensional simulations
- `experiments/wyart-cates/2d-lbm/` — two-dimensional lattice Boltzmann simulations (placeholder)
- `experiments/wyart-cates/oscillations/` — oscillatory simulations
