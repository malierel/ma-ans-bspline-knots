"""Helpers shared by the experiment scripts."""
from __future__ import annotations

import os
import sys
import time

import numpy as np
import yaml

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from src.algorithms.registry import ALGORITHMS, resolve_params  # noqa: E402
from src.problem import KnotProblem  # noqa: E402

RES = os.path.join(ROOT, "results")
FIG = os.path.join(ROOT, "figures")


def load_config():
    with open(os.path.join(ROOT, "experiments", "config.yaml"), encoding="utf-8") as fh:
        return yaml.safe_load(fh)


def single_run(case, alg, params, seed, budget, trace_every):
    """One optimisation run on one test case. Returns a plain dict (picklable)."""
    prob = KnotProblem(case.x, case.y, case.K)
    p = resolve_params(alg, params, prob.dim)
    t0 = time.perf_counter()
    r = ALGORITHMS[alg](prob, prob.bounds, budget, seed, trace_every=trace_every, **p)
    elapsed = time.perf_counter() - t0
    knots = prob.repair(r.best_x)
    sse = prob(r.best_x)
    return dict(case=case.name, alg=alg, seed=int(seed), sse=float(sse), rmse=prob.rmse(sse),
                best_f=float(r.best_f), nfe=int(r.nfe), time_s=elapsed,
                knots=[float(v) for v in knots], raw_x=[float(v) for v in r.best_x],
                trace_nfe=r.trace_nfe.tolist(), trace_best=[float(v) for v in r.trace_best],
                rank_deficient=int(prob.n_rank_deficient), params=p)
