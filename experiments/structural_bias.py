"""Structural-bias test on an uninformative objective.

Idea (Kononova et al., 2015): if the objective carries no information
(f(x) ~ U(0, 1), drawn independently at every call), an unbiased algorithm should
leave its final best point -- and its samples -- spread uniformly over the box.
Concentration in some region is a bias of the search operators.

Setting: D = 6 (the K used for F1-F3), box [0, 1]^D, the main budget (20,000 NFE),
bias.runs runs per algorithm, the tuned settings.
Recorded per algorithm:
  * final best positions (raw decision vectors)       -> results/bias_final_positions.csv
  * histogram (50 bins) of ALL evaluated coordinates  -> results/bias_sample_hist.csv
  * share of coordinates exactly on the bounds (clipping effect)
  * Kolmogorov-Smirnov test of the pooled final coordinates vs U(0, 1),
  * per-coordinate KS tests (one per dimension, alpha = 0.05) and the number of
    rejected H0, as in Piotrowski (2018, Sec. 5.2, Table 2) following Kononova et al.,
    chi-square test of the sample histogram vs uniform -> results/bias_tests.csv
"""
from __future__ import annotations

import json
import os

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from scipy import stats

from common import RES, load_config  # noqa: E402
from src.algorithms.registry import ALGORITHMS, resolve_params  # noqa: E402

ALGS = ["MA", "ANS", "PSO", "DE"]
EDGES = np.linspace(0.0, 1.0, 51)


class RandomObjective:
    def __init__(self, seed):
        self.rng = np.random.default_rng(seed)
        self.counts = np.zeros(EDGES.size - 1, dtype=np.int64)
        self.n_coord = 0
        self.n_on_bound = 0

    def __call__(self, x):
        x = np.asarray(x)
        self.counts += np.histogram(x, EDGES)[0]
        self.n_coord += x.size
        self.n_on_bound += int(np.sum((x <= 0.0) | (x >= 1.0)))
        return float(self.rng.random())


def one_run(alg, params, D, budget, seed):
    f = RandomObjective(seed + 777_000)          # objective noise stream separate from the optimiser
    b = np.array([[0.0, 1.0]] * D)
    r = ALGORITHMS[alg](f, b, budget, seed, trace_every=budget, **resolve_params(alg, params, D))
    return dict(alg=alg, seed=seed, best_x=r.best_x.tolist(), counts=f.counts.tolist(),
                n_coord=f.n_coord, n_on_bound=f.n_on_bound)


def main():
    cfg = load_config()
    bc = cfg.get("bias", {"runs": 50, "seed_base": 20000, "D": 6})
    with open(os.path.join(RES, "tuning_selected.json")) as fh:
        selected = json.load(fh)
    jobs = [(a, bc["seed_base"] + r) for a in ALGS for r in range(bc["runs"])]
    out = Parallel(n_jobs=cfg["n_jobs"])(
        delayed(one_run)(a, selected[a], bc["D"], cfg["budget_nfe"], s) for a, s in jobs)

    fin, hist, tests = [], [], []
    for a in ALGS:
        oa = [o for o in out if o["alg"] == a]
        X = np.array([o["best_x"] for o in oa])
        for o in oa:
            fin.append({"alg": a, "seed": o["seed"], **{f"x{j+1}": v for j, v in enumerate(o["best_x"])}})
        counts = np.sum([o["counts"] for o in oa], axis=0)
        for i, c in enumerate(counts):
            hist.append(dict(alg=a, bin_lo=EDGES[i], bin_hi=EDGES[i + 1], count=int(c)))
        ks = stats.kstest(X.ravel(), "uniform")
        p_coord = [stats.kstest(X[:, j], "uniform").pvalue for j in range(X.shape[1])]
        chi = stats.chisquare(counts)
        n_coord = sum(o["n_coord"] for o in oa)
        n_bound = sum(o["n_on_bound"] for o in oa)
        frac = counts / counts.sum()
        tests.append(dict(alg=a, runs=len(oa), D=bc["D"],
                          final_ks_stat=ks.statistic, final_ks_p=ks.pvalue,
                          ks_coord_rejected=int(np.sum(np.array(p_coord) < 0.05)),
                          ks_coord_min_p=float(np.min(p_coord)),
                          final_mean=X.mean(), final_share_on_bounds=np.mean((X <= 0) | (X >= 1)),
                          final_share_centre_0p25_0p75=np.mean((X > 0.25) & (X < 0.75)),
                          sample_chi2=chi.statistic, sample_chi2_p=chi.pvalue,
                          sample_share_on_bounds=n_bound / n_coord,
                          sample_first_bin_share=frac[0], sample_last_bin_share=frac[-1],
                          sample_centre_share_0p25_0p75=frac[(EDGES[:-1] >= 0.25) & (EDGES[1:] <= 0.75)].sum()))
    pd.DataFrame(fin).to_csv(os.path.join(RES, "bias_final_positions.csv"), index=False)
    pd.DataFrame(hist).to_csv(os.path.join(RES, "bias_sample_hist.csv"), index=False)
    t = pd.DataFrame(tests)
    t.to_csv(os.path.join(RES, "bias_tests.csv"), index=False)
    pd.set_option("display.width", 250)
    print(t.to_string(index=False, float_format=lambda v: f"{v:.4g}"))


if __name__ == "__main__":
    main()
