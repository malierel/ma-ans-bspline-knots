"""Many optimisation runs in parallel on an NVIDIA GPU (CuPy, kernels.cu).

run_batch(alg, X, Y, data_idx, D, budget, seeds, params) carries out one run per entry
of data_idx. Y holds one data set per row; all data sets share the grid X on [0, 1].
Final SSE values are recomputed by the caller with the NumPy code (lstsq).
"""
from __future__ import annotations

import os

import numpy as np

from ..algorithms.registry import DEFAULTS

MAXD = 16
GEN_NFE = {"MA": 61, "ANS": 20, "PSO": 40, "DE": 40}      # evaluations per generation
_mod = None


def _module():
    global _mod
    if _mod is None:
        import cupy as cp
        src = open(os.path.join(os.path.dirname(__file__), "kernels.cu"), encoding="ascii").read()
        _mod = cp.RawModule(code=src, options=("-std=c++14",))
    return _mod


def device_name() -> str:
    import cupy as cp
    return cp.cuda.runtime.getDeviceProperties(0)["name"].decode()


def _launch(name, count, args, block=128):
    _module().get_function(name)(((count + block - 1) // block,), (block,), args)


def param_vector(alg, params):
    """Kernel parameters; ANS n = D is passed as 0 because D differs between runs."""
    p = {**DEFAULTS[alg], **params}
    if alg == "ANS":
        n = {"one": 1, "full": 0}[p["n_rule"]] if "n_rule" in p else p["n"]
        assert p["m"] == 20
        return [p["sigma"], n]
    if alg == "PSO":
        assert p["n_pop"] == 40
        return [p[k] for k in ("c1", "c2", "w_max", "w_min", "vmax_frac")]
    if alg == "DE":
        assert p["n_pop"] == 40
        return [p["F"], p["CR"]]
    assert (p["n_pop"], p["cross_rate"], p["mutant_frac"], p["distance"], p["dance_gravity"], p["split"]) == \
        (20, 0.95, 0.05, "euclidean", False, "random")
    return [p[k] for k in ("a1", "a2", "beta", "d", "fl", "g", "delta_d", "delta_fl", "vmax_frac",
                           "mut_sigma_frac", "mut_rate")]


def eval_batch(Z, X, y):
    """SSE of every row of Z on the GPU (used to validate the kernel)."""
    import cupy as cp
    Z = np.ascontiguousarray(Z, dtype=np.float64)
    out = cp.empty(len(Z))
    _launch("eval_batch", len(Z), (cp.asarray(Z), np.int32(Z.shape[1]), cp.asarray(X), cp.asarray(y),
                                   np.int32(len(X)), out, np.int32(len(Z))))
    return out.get()


def run_batch(alg, X, Y, data_idx, D, budget, seeds, params, evals_per_launch=2000):
    import cupy as cp
    n = len(data_idx)
    size = cp.empty(1, cp.int32)
    _launch("run_size", 1, (size,), block=1)
    state = cp.zeros(n * int(size[0]), cp.uint8)
    budget = np.broadcast_to(np.asarray(budget, np.int32), n)
    D = np.broadcast_to(np.asarray(D, np.int32), n)
    assert D.max() <= MAXD
    _launch("init_runs", n, (state, cp.asarray(np.asarray(data_idx, np.int32)), cp.asarray(D.copy()),
                             cp.asarray(budget.copy()), cp.asarray(np.asarray(seeds, np.uint64)), np.int32(n)))
    gX, gY = cp.asarray(X), cp.asarray(np.ascontiguousarray(Y))
    p = cp.asarray(param_vector(alg, params), dtype=cp.float64)
    gens = max(1, evals_per_launch // GEN_NFE[alg])
    todo = int(budget.max()) // GEN_NFE[alg] + 2
    while todo > 0:
        _launch("run_" + alg, n, (state, gX, gY, np.int32(len(X)), p, np.int32(gens), np.int32(n)))
        cp.cuda.Stream.null.synchronize()
        todo -= gens
    f, x, nfe = cp.empty(n), cp.empty((n, MAXD)), cp.empty(n, cp.int32)
    _launch("collect", n, (state, f, x, nfe, np.int32(n)))
    nfe = nfe.get()
    assert (nfe == budget).all(), "budget not used exactly"
    return f.get(), x.get(), nfe
