"""Extra experiments on the GPU: validation of the port, noise robustness, larger budgets.

Writes results/gpu_validation_runs.csv, noise_runs.csv, noise_bic_scan.csv, noise_bic_choice.csv,
noise_bic_runs.csv, budget_runs.csv and gpu_info.json (all in results/). Without CuPy or an NVIDIA GPU the step is skipped and the stored
files are used by the later steps.

Every final SSE is recomputed with the NumPy code (repair + lstsq), and the error against
the noise-free function, rmse_true = sqrt(mean_i (s(x_i) - f(x_i))^2), is added.
"""
from __future__ import annotations

import json
import os
import sys
import time
from dataclasses import replace

import numpy as np
import pandas as pd

from common import RES, load_config  # noqa: E402
from src.bspline import basis_matrix_fast  # noqa: E402
from src.problem import KnotProblem  # noqa: E402
from src.testfunctions import TestCase, get_test_cases  # noqa: E402

ALGS = ["MA", "ANS", "PSO", "DE"]


def finish(case, raw_x):
    """Final knots, SSE and error to the true function, computed on the CPU."""
    prob = KnotProblem(case.x, case.y, case.K)
    knots, t, coef, sse, rank = prob.fit(raw_x)
    assert rank == case.K + 3
    s = basis_matrix_fast(case.x, t) @ coef
    return knots, sse, float(np.sqrt(np.mean((s - case.f_true) ** 2)))


def run_all(cases, labels, runs, budgets, seed_base, selected):
    """All (data set, budget, run) combinations for each algorithm, one GPU batch per algorithm."""
    from src.gpu.runner import run_batch
    Y = np.array([c.y for c in cases])
    di, bi, ri = (a.ravel() for a in np.meshgrid(np.arange(len(cases)), np.arange(len(budgets)),
                                                 np.arange(runs), indexing="ij"))
    K = np.array([c.K for c in cases])
    rows, secs, nfe_total = [], {}, 0
    for ia, alg in enumerate(ALGS):
        seeds = seed_base + ia * len(di) + np.arange(len(di))
        t0 = time.perf_counter()
        f, x, nfe = run_batch(alg, cases[0].x, Y, di, K[di], np.asarray(budgets)[bi], seeds, selected[alg])
        secs[alg] = time.perf_counter() - t0
        nfe_total += int(nfe.sum())
        for i in range(len(di)):
            c = cases[di[i]]
            knots, sse, err = finish(c, x[i, :c.K])
            assert abs(sse - f[i]) <= 1e-9 * sse, (c.name, alg, sse, f[i])
            rows.append({**labels[di[i]], "alg": alg, "budget": int(budgets[bi[i]]), "run": int(ri[i]),
                         "seed": int(seeds[i]), "nfe": int(nfe[i]), "sse": sse, "rmse_true": err,
                         "knots": " ".join(f"{v:.6f}" for v in knots)})
        print(f"  {alg}: {len(di)} runs in {secs[alg]:.1f} s", flush=True)
    return pd.DataFrame(rows), sum(secs.values()), nfe_total


def main():
    try:
        import cupy
        from src.gpu.runner import device_name
        dev = device_name()
    except Exception as e:                                   # no CuPy / no GPU
        need = ["gpu_validation_runs.csv", "noise_runs.csv", "noise_bic_choice.csv", "noise_bic_runs.csv", "budget_runs.csv"]
        have = all(os.path.exists(os.path.join(RES, n)) for n in need)
        print(f"GPU not available ({type(e).__name__}); " + ("using the stored result files" if have else "files missing"))
        return 0 if have else 1
    only = sys.argv[1:]                                      # "noise_bic": run only this experiment
    cfg = load_config()
    g, N, B = cfg["gpu"], cfg["data"]["N"], cfg["budget_nfe"]
    with open(os.path.join(RES, "tuning_selected.json")) as fh:
        sel = json.load(fh)
    info = {}
    if only:                                                 # keep the entries of the other experiments
        with open(os.path.join(RES, "gpu_info.json")) as fh:
            info = json.load(fh)
    info |= {"device": dev, "cupy": cupy.__version__}
    base = get_test_cases(N, cfg["data"]["noise_ratio"])

    def record(name, out):
        df, sec, nfe = out
        df.to_csv(os.path.join(RES, name + "_runs.csv"), index=False)
        info[name] = dict(runs=len(df), nfe=nfe, seconds=round(sec, 1), nfe_per_s=round(nfe / sec))
        print(name, info[name], flush=True)

    v = g["validation"]
    if not only:
        record("gpu_validation", run_all(base, [dict(case=c.name) for c in base], v["runs"], [B], v["seed_base"], sel))

    v = g["noise"]
    cases, labels = [], []
    for ratio in v["noise_ratios"]:
        for k, c in enumerate(get_test_cases(N, ratio), 1):
            for r in range(v["realisations"]):
                s = v["data_seed_base"] + 100 * k + r
                cases.append(TestCase(c.name, c.label, c.func, K=c.K, N=N, noise_ratio=ratio, data_seed=s))
                labels.append(dict(case=c.name, noise_ratio=ratio, realisation=r, data_seed=s))
    if not only:
        record("noise", run_all(cases, labels, v["runs"], [B], v["seed_base"], sel))

    # K chosen by BIC for each of the same data sets, then fresh runs at that K
    v = g["noise_bic"]
    ks = v["K_values"]
    scan_cases = [replace(c, K=k) for c in cases for k in ks]
    scan_labels = [{**l, "K": k} for l in labels for k in ks]
    scan, sec, nfe = run_all(scan_cases, scan_labels, v["scan_runs"], [B], v["scan_seed_base"], sel)
    info["noise_bic_scan"] = dict(runs=len(scan), nfe=nfe, seconds=round(sec, 1))
    key = ["case", "noise_ratio", "realisation"]
    low = scan.groupby(key + ["K"]).sse.min().reset_index()
    low["BIC"] = N * np.log(low.sse / N) + (2 * low.K + 3) * np.log(N)
    low.to_csv(os.path.join(RES, "noise_bic_scan.csv"), index=False)
    pick = low.loc[low.groupby(key).BIC.idxmin(), key + ["K"]]
    pick.to_csv(os.path.join(RES, "noise_bic_choice.csv"), index=False)
    kk = pick.set_index(key).K
    chosen = [int(kk[(l["case"], l["noise_ratio"], l["realisation"])]) for l in labels]
    record("noise_bic", run_all([replace(c, K=k) for c, k in zip(cases, chosen)],
                                [{**l, "K": k} for l, k in zip(labels, chosen)],
                                v["runs"], [B], v["seed_base"], sel))

    v = g["budget"]
    c = [c for c in base if c.name == v["case"]]
    if not only:
        record("budget", run_all(c, [dict(case=v["case"])], v["runs"], v["budgets"], v["seed_base"], sel))

    with open(os.path.join(RES, "gpu_info.json"), "w") as fh:
        json.dump(info, fh, indent=1)
    return 0


if __name__ == "__main__":
    sys.exit(main())
