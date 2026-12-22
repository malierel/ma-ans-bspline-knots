"""Extra experiment: choosing the number of interior knots K with BIC (and AIC).

For every test function and every K in bic.K_values, every algorithm is run
bic.runs times (seed = bic.seed_base + r) with the main budget and tuned settings.
For each (function, K) the lowest SSE over all runs and algorithms is used to compute
  BIC = N ln(SSE/N) + q ln N,  AIC = N ln(SSE/N) + 2 q,  q = (K + 3) coefficients + K knots.
K* = argmin BIC. We also report the K chosen from each algorithm's own best SSE.
Writes results/bic_runs.csv and results/bic_summary.csv.
"""
from __future__ import annotations

import json
import os
from dataclasses import replace

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

from common import RES, load_config  # noqa: E402
from src.algorithms.registry import ALGORITHMS, resolve_params  # noqa: E402
from src.problem import KnotProblem  # noqa: E402
from src.testfunctions import get_test_cases  # noqa: E402

ALGS = ["MA", "ANS", "PSO", "DE"]


def run(case, K, alg, params, seed, budget):
    prob = KnotProblem(case.x, case.y, K)
    r = ALGORITHMS[alg](prob, prob.bounds, budget, seed, trace_every=budget,
                        **resolve_params(alg, params, K))
    sse = prob(r.best_x)
    return dict(case=case.name, K=K, alg=alg, seed=seed, sse=sse,
                knots=" ".join(f"{v:.6f}" for v in prob.repair(r.best_x)))


def main():
    cfg = load_config()
    bc = cfg["bic"]
    with open(os.path.join(RES, "tuning_selected.json")) as fh:
        selected = json.load(fh)
    cases = get_test_cases(cfg["data"]["N"], cfg["data"]["noise_ratio"])
    jobs = [(c, K, a, bc["seed_base"] + r) for c in cases for K in bc["K_values"]
            for a in ALGS for r in range(bc["runs"])]
    out = Parallel(n_jobs=cfg["n_jobs"])(
        delayed(run)(c, K, a, selected[a], s, cfg["budget_nfe"]) for c, K, a, s in jobs)
    df = pd.DataFrame(out)
    df.to_csv(os.path.join(RES, "bic_runs.csv"), index=False)

    rows = []
    for c in cases:
        n = c.N
        for K in bc["K_values"]:
            sub = df[(df.case == c.name) & (df.K == K)]
            q = 2 * K + 3
            rec = dict(case=c.name, K=K, q=q, sse_best=sub.sse.min())
            rec["BIC"] = n * np.log(rec["sse_best"] / n) + q * np.log(n)
            rec["AIC"] = n * np.log(rec["sse_best"] / n) + 2 * q
            for a in ALGS:
                s = sub[sub.alg == a].sse.min()
                rec[f"sse_{a}"] = s
                rec[f"BIC_{a}"] = n * np.log(s / n) + q * np.log(n)
            rows.append(rec)
    summ = pd.DataFrame(rows)
    summ["K_main"] = summ["case"].map({c.name: c.K for c in cases})
    summ.to_csv(os.path.join(RES, "bic_summary.csv"), index=False)
    best = []
    for name, g in summ.groupby("case"):
        r = dict(case=name, K_main=int(g.K_main.iloc[0]),
                 K_bic=int(g.loc[g.BIC.idxmin(), "K"]), K_aic=int(g.loc[g.AIC.idxmin(), "K"]))
        for a in ALGS:
            r[f"K_bic_{a}"] = int(g.loc[g[f"BIC_{a}"].idxmin(), "K"])
        best.append(r)
    best = pd.DataFrame(best)
    best.to_csv(os.path.join(RES, "bic_choice.csv"), index=False)
    print(best.to_string(index=False))


if __name__ == "__main__":
    main()
