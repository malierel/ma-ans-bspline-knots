# Free-knot quadratic B-spline fitting: MA vs ANS

Code, data and paper for the comparison of the Mayfly Optimization Algorithm (MA)
and Across Neighborhood Search (ANS), with PSO and DE as baselines, on free-knot
quadratic B-spline approximation of noisy data.

Mehmet Ali Erel, Computer Engineering Department, Eskisehir Osmangazi University.

## Setup

Python 3 (tested with 3.14.5) and the packages in `requirements.txt`:

```
pip install -r requirements.txt
```

The extra experiments (noise levels, larger budgets) run on an NVIDIA GPU through CuPy:

```
pip install "cupy-cuda12x[ctk]==14.3.0"
```

Without CuPy or a GPU this step is skipped and the stored result files are used.

To compile the paper, a LaTeX distribution with `pdflatex` and `bibtex` is needed
(tested with MiKTeX). Without LaTeX everything else still runs; only the last step is skipped.

## Reproduce everything

```
python experiments/run_all.py
```

This runs, in order:

| step | script | output |
|---|---|---|
| tests | `tests/` (unittest) | B-spline vs SciPy, repair, budget, Sphere/Rastrigin checks |
| describe | `describe_testcases.py` | `results/testcases.csv`, `landscape_probe.csv`, data |
| ma_repro | `ma_reproduction.py` | `results/ma_reproduction.csv` (MA vs its paper, Sphere/Rastrigin 50-D) |
| tune | `tune.py` | `results/tuning_*.csv/json` (common tuning on F0) |
| main | `run_main.py` | `results/main_runs.json/csv` (5 functions x 4 algorithms x 30 runs) |
| analyze | `analyze.py` | statistics, Wilcoxon, Friedman, convergence, knot histograms |
| bias | `structural_bias.py` | structural-bias test (1000 runs per algorithm) |
| bic | `bic.py` | choice of K by BIC/AIC |
| gpu | `gpu_experiments.py` | `results/noise_runs.csv`, `noise_bic_runs.csv`, `budget_runs.csv`, `gpu_validation_runs.csv` (GPU) |
| extra | `analyze_extra.py` | true error, effect sizes, statistics of the GPU experiments |
| figures | `make_figures.py` | `figures/*.pdf` and `*.png` |
| tables | `make_tables.py` | `paper/tables/*.tex` |
| turkish | `make_turkish.py` | `paper/tables_tr/`, `figures/tr/`; compares the numbers of `main_tr.tex` and `main.tex` |
| check | `check_paper_numbers.py` | checks every number in the paper text against `results/` |
| paper | `build_paper.py` | `paper/main.pdf`, `paper/main_tr.pdf` (Turkish), `paper/long_version/main.pdf` |

Options: `--skip-bic` (skip the BIC experiment), `--from STEP` (start at a step,
e.g. `--from figures` to redraw figures and tables from existing results).

All experiment settings are in `experiments/config.yaml`. Runs are parallel
(`n_jobs: -1`); on a 12-thread machine the whole pipeline took 42 minutes
(main study 7 min, bias test 15 min, BIC experiment 16 min). A second full run
reproduced every result file exactly (run-time columns aside). The GPU step takes about
23 minutes more on an RTX 2070 SUPER, most of it for the 200,000-evaluation runs on F4.

## Seeds

| what | seeds |
|---|---|
| data noise of F0-F5 | 100 (F0), 101-105 (F1-F5), fixed in `src/testfunctions.py` |
| main study | run r uses seed 1000 + r, r = 0..29, the same for every algorithm |
| tuning (F0) | 10000 + r, r = 0..9 |
| structural bias | 20000 + r, r = 0..999 (objective noise stream: seed + 777000) |
| BIC experiment | 30000 + r, r = 0..4 |
| MA reproduction | 0..4 |
| GPU experiments | see `gpu:` in `experiments/config.yaml` (own generator, xoshiro256++) |

Every run uses its own `numpy.random.default_rng(seed)`, so results do not depend
on the number of parallel workers.

## Layout

```
src/bspline.py            Cox-de Boor basis (reference and fast version), clamped knot vector
src/problem.py            KnotProblem: repair, least squares (lstsq), SSE/RMSE, AIC/BIC
src/testfunctions.py      F0 (tuning) and F1-F5
src/algorithms/           common.py (budgeted evaluator), ma.py, ans.py, pso.py, de.py, registry.py
src/gpu/                  kernels.cu (CUDA port of objective and algorithms), runner.py
tests/                    unit tests
experiments/              config.yaml, run_all.py and the step scripts
results/                  raw results (CSV/JSON); every table and figure is made from these
figures/                  figures (PDF for the paper, PNG for viewing)
paper/long_version/       earlier 24-page version with all tables and figures (tex and pdf)
paper/                    main.tex, refs.bib, tables/, main.pdf
docs/decisions.md         decisions and assumptions, stage by stage
refs_pdf/                 source papers used for the implementation (not redistributed)
```

## Notes on the implementations

* **MA** (`src/algorithms/ma.py`): the IMA variant of Zervoudakis & Tsafarakis (2020).
  Details the paper does not specify were taken from the authors' MATLAB code
  (github.com/KZervoudakis/Mayfly-Optimization-Algorithm-in-Matlab); where code and
  paper disagree, the paper is followed. The docstring lists every such point (C1-C8, D1-D5).
* **ANS** (`src/algorithms/ans.py`): Algorithm 1 of Wu (2016); no restart rule.
  The across degree n was chosen by the common tuning (n = D).
* Bound handling is clipping for all algorithms; knot constraints are handled by a
  repair operator in the objective (`src/problem.py`).
