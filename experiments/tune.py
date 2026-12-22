"""Common tuning procedure (same for every algorithm).

Each algorithm has a small list of candidate settings (config.yaml, tuning.candidates).
Every candidate is run tuning.runs times on the tuning function F0 (never used in
the comparison) with the main budget. The candidate with the lowest median final
SSE is selected (ties: lower mean).

Writes results/tuning_raw.csv and results/tuning_selected.json.
"""
from __future__ import annotations

import json
import os

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

from common import RES, load_config, single_run  # noqa: E402
from src.testfunctions import get_tuning_case  # noqa: E402


def main():
    cfg = load_config()
    tc = cfg["tuning"]
    case = get_tuning_case(cfg["data"]["N"], cfg["data"]["noise_ratio"])
    jobs = []
    for alg, cands in tc["candidates"].items():
        for ci, params in enumerate(cands):
            for r in range(tc["runs"]):
                jobs.append((alg, ci, params, tc["seed_base"] + r))
    out = Parallel(n_jobs=cfg["n_jobs"])(
        delayed(single_run)(case, alg, params, seed, cfg["budget_nfe"], cfg["trace_every"])
        for alg, ci, params, seed in jobs)
    rows = []
    for (alg, ci, params, seed), o in zip(jobs, out):
        rows.append(dict(alg=alg, candidate=ci, params=json.dumps(params, sort_keys=True),
                         seed=seed, sse=o["sse"], time_s=o["time_s"]))
    df = pd.DataFrame(rows)
    os.makedirs(RES, exist_ok=True)
    df.to_csv(os.path.join(RES, "tuning_raw.csv"), index=False)
    summ = df.groupby(["alg", "candidate", "params"])["sse"].agg(["median", "mean", "std", "min"]).reset_index()
    selected = {}
    for alg, g in summ.groupby("alg"):
        best = g.sort_values(["median", "mean"]).iloc[0]
        selected[alg] = json.loads(best["params"])
    with open(os.path.join(RES, "tuning_selected.json"), "w") as fh:
        json.dump(selected, fh, indent=2)
    summ.to_csv(os.path.join(RES, "tuning_summary.csv"), index=False)
    print(summ.to_string(index=False))
    print("selected:", json.dumps(selected))


if __name__ == "__main__":
    main()
