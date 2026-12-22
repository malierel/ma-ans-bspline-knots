"""Stage 2: describe the test cases.

Writes
  results/testcases.csv          one row per test function (N, K, sigma, delta, reference SSEs)
  results/testcases_data.json    the exact (x, y, f_true) data used in all experiments
  results/landscape_probe.csv    multistart Nelder-Mead probe (local minima spread)
  figures/testcases_preview.pdf  data + true function per test case
"""
from __future__ import annotations

import json
import os
import sys

import numpy as np
import pandas as pd
from scipy.optimize import minimize

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from src.problem import KnotProblem  # noqa: E402
from src.testfunctions import get_test_cases  # noqa: E402

RES = os.path.join(ROOT, "results")
FIG = os.path.join(ROOT, "figures")


def landscape_probe(prob: KnotProblem, n_starts: int = 30, seed: int = 2024, maxfev: int = 3000):
    """Nelder-Mead from random starts; returns the final SSE of each start."""
    rng = np.random.default_rng(seed)
    finals = []
    for _ in range(n_starts):
        z0 = np.sort(rng.uniform(prob.a, prob.b, prob.K))
        r = minimize(prob, z0, method="Nelder-Mead",
                     options={"maxfev": maxfev, "xatol": 1e-6, "fatol": 1e-12})
        finals.append(float(r.fun))
    return np.array(finals)


def main():
    os.makedirs(RES, exist_ok=True)
    os.makedirs(FIG, exist_ok=True)
    cases = get_test_cases()
    rows, probe_rows, data = [], [], {}
    for c in cases:
        prob = KnotProblem(c.x, c.y, c.K)
        uni = np.linspace(0, 1, c.K + 2)[1:-1]
        sse_uni = prob(uni)
        floor = (c.N - (c.K + 3)) * c.sigma ** 2  # E[SSE] if the model were exact
        sse_true = prob(c.true_knots) if c.true_knots is not None else np.nan
        finals = landscape_probe(prob)
        rows.append(dict(name=c.name, label=c.label, features=c.features, N=c.N, K=c.K,
                         dim=c.K, n_coef=c.K + 3, noise_ratio=c.noise_ratio,
                         sigma_noise=c.sigma, delta=prob.delta, data_seed=c.data_seed,
                         sse_uniform_knots=sse_uni, sse_noise_floor=floor,
                         sse_true_knots=sse_true,
                         true_knots=(" ".join(f"{v:.2f}" for v in c.true_knots)
                                     if c.true_knots is not None else "")))
        probe_rows.append(dict(name=c.name, nm_starts=finals.size, nm_best=finals.min(),
                               nm_median=np.median(finals), nm_worst=finals.max(),
                               nm_distinct_1pct=int(np.unique(np.round(np.log(finals) / 0.01)).size)))
        data[c.name] = dict(x=c.x.tolist(), y=c.y.tolist(), f_true=c.f_true.tolist(),
                            sigma=c.sigma, K=c.K, data_seed=c.data_seed)
    pd.DataFrame(rows).to_csv(os.path.join(RES, "testcases.csv"), index=False)
    pd.DataFrame(probe_rows).to_csv(os.path.join(RES, "landscape_probe.csv"), index=False)
    with open(os.path.join(RES, "testcases_data.json"), "w") as fh:
        json.dump(data, fh)

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 9, "axes.labelsize": 9, "legend.fontsize": 8})
    fig, axes = plt.subplots(1, 5, figsize=(13, 2.6))
    xx = np.linspace(0, 1, 2000)
    for ax, c in zip(axes, cases):
        ax.plot(c.x, c.y, ".", ms=2.5, color="0.55", label="data")
        ff = c.func(xx).astype(float)
        ff[1:][np.abs(np.diff(ff)) > 0.2] = np.nan  # do not draw the jump of F3 as a line
        ax.plot(xx, ff, "-", lw=1.2, color="C0", label="true $f$")
        if c.true_knots is not None:
            for k in c.true_knots:
                ax.axvline(k, color="C3", lw=0.8, ls=":")
        ax.set_title(f"{c.name}: {c.label}", fontsize=9)
        ax.set_xlabel("$x$")
    axes[0].set_ylabel("$y$")
    axes[0].legend(loc="upper left", frameon=False)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "testcases_preview.pdf"))
    fig.savefig(os.path.join(FIG, "testcases_preview.png"), dpi=130)
    print(pd.DataFrame(rows)[["name", "N", "K", "sigma_noise", "delta", "sse_uniform_knots",
                              "sse_noise_floor", "sse_true_knots"]].to_string(index=False))
    print(pd.DataFrame(probe_rows).to_string(index=False))


if __name__ == "__main__":
    main()
