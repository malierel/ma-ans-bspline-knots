"""Main comparison: every (test function, algorithm) pair, main.runs independent runs.

Seeds: run r uses seed = main.seed_base + r for every algorithm and function.
Algorithm settings: results/tuning_selected.json (common tuning procedure).
Writes
  results/main_runs.json   one record per run (final SSE, knots, trace, time, ...)
  results/main_runs.csv    the same without the traces
"""
from __future__ import annotations

import json
import os
import time

import pandas as pd
from joblib import Parallel, delayed

from common import RES, load_config, single_run  # noqa: E402
from src.testfunctions import get_test_cases  # noqa: E402

ALGS = ["MA", "ANS", "PSO", "DE"]


def main():
    cfg = load_config()
    with open(os.path.join(RES, "tuning_selected.json")) as fh:
        selected = json.load(fh)
    cases = get_test_cases(cfg["data"]["N"], cfg["data"]["noise_ratio"])
    mc = cfg["main"]
    jobs = [(c, a, mc["seed_base"] + r) for c in cases for a in ALGS for r in range(mc["runs"])]
    t0 = time.perf_counter()
    out = Parallel(n_jobs=cfg["n_jobs"], verbose=0)(
        delayed(single_run)(c, a, selected[a], s, cfg["budget_nfe"], cfg["trace_every"])
        for c, a, s in jobs)
    wall = time.perf_counter() - t0
    for o, (c, a, s) in zip(out, jobs):
        o["run"] = s - mc["seed_base"]
    with open(os.path.join(RES, "main_runs.json"), "w") as fh:
        json.dump(out, fh)
    flat = pd.DataFrame([{k: v for k, v in o.items() if k not in ("trace_nfe", "trace_best", "params")}
                         | {"params": json.dumps(o["params"], sort_keys=True)} for o in out])
    flat["knots"] = flat["knots"].apply(lambda v: " ".join(f"{t:.6f}" for t in v))
    flat["raw_x"] = flat["raw_x"].apply(lambda v: " ".join(f"{t:.6f}" for t in v))
    flat.to_csv(os.path.join(RES, "main_runs.csv"), index=False)
    print(f"{len(out)} runs in {wall:.1f} s wall time")


if __name__ == "__main__":
    main()
