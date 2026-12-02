# TSA-LOAC-NOF: adaptive control of TSA natural gas dehydration

Code and data for the article

> J. Sevinov, I. Siddikov, G. Nashvandova, U. Mamirov, N. Bobomurodov, A. Abdusalomov,
> *Identification-Based Locally Optimal Adaptive Control of Temperature-Swing Adsorption Dehydration
> of Natural Gas with a Non-Iterative Regularized Factorization Solver*, Algorithms (under review).

The folder contains the first-principles cycle-resolved model of a two-bed 4A-sieve TSA unit, the
recursive identifier, the locally optimal adaptive controllers (direct inversion, Tikhonov, truncated SVD,
pivoted LDLᵀ with skeleton pseudo-inverse, with and without the null-space economic step), the Monte Carlo
protocol and the scripts that produce every figure, table and number of the paper.

## Files

| File | Purpose |
|---|---|
| `config.py` | all model, scenario and controller settings (Table 2 and Section 3 of the paper) |
| `tsa_sim.py` | cycle-resolved bed model (Section 3.2), Numba kernels |
| `loac.py` | RLS identifier, pivoted LDLᵀ, skeleton pseudo-inverse, rank threshold, control laws |
| `closed_loop.py` | scenarios, controllers, closed-loop run and performance indices |
| `grid_opt.py` | energy-optimal operating point and setpoints → `data/grid_opt.json` |
| `run_experiments.py` | main Monte Carlo study, tuning sweeps, gain analysis, flop counts, numerical checks → `data/results.json`, `data/runs.json`, `data/curves.json` |
| `revision_r1.py` | computations added in the revision: re-optimized schedule, updated setpoints, supervisory logic, 50-cell and non-isothermal models, finite-difference gain check, 50-run study |
| `revision_r1_analyze.py` | statistics for the revision (bootstrap intervals, Holm adjustment, threshold validation) → `data/r1_values.json` |
| `fig_*.py`, `make_tables.py`, `figstyle.py` | figures (PDF and 600 dpi PNG) and LaTeX tables |
| `make_all.py` | runs all figure and table scripts; output goes to `article/figures` and `article/tables` |
| `data/` | stored results of all runs, so figures and tables can be rebuilt without rerunning the simulations |
| `figures/` | the figures as used in the paper |

## Requirements

Python 3.12 and the packages in `requirements.txt`:

```
pip install -r requirements.txt
```

## Reproducing the results

Rebuild figures and tables from the stored data (a few seconds):

```
python make_all.py
python revision_r1_analyze.py
```

Rerun everything from scratch (times on an 8-core desktop):

```
python grid_opt.py              # ~1 h, setpoint grid search
python run_experiments.py       # ~20 min, main study
python revision_r1.py check     # confirms that the revision code reproduces data/runs.json
python revision_r1.py grids     # ~70 min, re-optimization, 50-cell and non-isothermal grids
python revision_r1.py runs      # ~15 min
python revision_r1.py runs2     # ~6 min
python revision_r1_analyze.py
python make_all.py
```

## Random seeds

All random numbers come from the NumPy default generator:

| Runs | Seeds |
|---|---|
| tuning runs | 101–104 |
| evaluation runs | 20261108–20261117 |
| additional runs of stress test S1 | 20261208–20261227 |
| additional nominal runs (50-run study) | 20261308–20261347 |

## License

MIT, see `LICENSE`. If you use this code, please cite the article above (see `CITATION.cff`).
