"""Statistics of the extra experiments and of the error against the true function.

From results/main_runs.json (CPU main study):
  true_error_main.csv      error to the noise-free function per run
  true_error_summary.csv   its median per (function, algorithm), references, rank correlation with SSE
  effect_size.csv          Vargha-Delaney A12 on the final SSE for every pair
From the GPU runs (gpu_experiments.py):
  gpu_validation.csv       rank-sum test GPU vs CPU for each (function, algorithm), Holm over the 20 tests
  noise_medians.csv        median SSE / true error over 30 runs per data set
  noise_ranks.csv          mean ranks over data sets, Friedman p, per noise level and overall
  noise_pairs.csv          Wilcoxon signed-rank tests over the data sets (paired by data set), Holm
  noise_wtl.csv            wins/ties/losses of per-data-set rank-sum tests (Holm over 6 pairs)
  noise_excess.csv         median excess of the SSE over the best SSE found on the data set, and the
                           median (over data sets) rank correlation of SSE and true error over all runs
  noise_bic_*.csv          the same statistics for the study with K chosen by BIC
  noise_bic_vs_fixed.csv   true error with BIC-chosen K against the fixed K (signed-rank, Holm over 4)
  noise_bic_k.csv          chosen K per function and noise level
  budget_summary.csv, budget_pairs.csv   F4 with larger budgets

Runs that end at the same solution must count as ties. SSE values are therefore compared
after rounding to 9 significant digits. The true error is not at a minimum there, so it
changes linearly with the remaining knot error (about 1e-7 relative); it is compared after
rounding to 4 significant digits.
"""
from __future__ import annotations

import itertools
import json
import os

import numpy as np
import pandas as pd
from scipy import stats

from analyze import ALGS, ALPHA, HIT_TOL, holm, r9, ranksum  # noqa: E402
from common import RES  # noqa: E402
from gpu_experiments import finish  # noqa: E402
from src.testfunctions import get_test_cases  # noqa: E402

PAIRS = list(itertools.combinations(ALGS, 2))


def r4(v):
    v = np.asarray(v, dtype=float)
    return np.array([float(f"{x:.3e}") for x in v.ravel()]).reshape(v.shape)


def a12(x, y):
    """P(X < Y) + 0.5 P(X = Y): chance that a run of X ends with a lower value than one of Y."""
    d = np.sign(np.subtract.outer(y, x))
    return float(np.mean((d + 1) / 2))


def ranksum_family(groups):
    """Holm-corrected rank-sum tests over the 6 pairs; '+': first method significantly lower."""
    ps, zs = [], []
    for a, b in PAIRS:
        xa, xb = groups[a], groups[b]
        z, p = ranksum(xa, xb)
        ps.append(p); zs.append(z)
    adj = holm(ps)
    return [dict(A=a, B=b, p=p, p_holm=q, A12=a12(groups[a], groups[b]),
                 result="=" if q >= ALPHA else ("+" if z < 0 else "-"))
            for (a, b), p, q, z in zip(PAIRS, ps, adj, zs)]


def save(df, name):
    df.to_csv(os.path.join(RES, name + ".csv"), index=False)
    print(f"\n[{name}]\n" + df.to_string(index=False, float_format=lambda v: f"{v:.5g}"))


def noise_stats(name):
    """Statistics of one noise study (name: noise or noise_bic). Returns the medians per data set."""
    n = pd.read_csv(os.path.join(RES, name + "_runs.csv"))
    n["sse9"], n["err9"] = r9(n.sse), r4(n.rmse_true)
    key = ["noise_ratio", "case", "realisation"]
    med = n.groupby(key + ["alg"]).agg(sse=("sse9", "median"), err=("err9", "median")).reset_index()
    best = n.groupby(key)["sse9"].min().rename("best_known")
    med = med.merge(best, on=key)
    med["excess"] = med.sse / med.best_known - 1
    med.to_csv(os.path.join(RES, name + "_medians.csv"), index=False)

    levels = sorted(n.noise_ratio.unique())
    ranks, pairs = [], []
    for metric in ["sse", "err"]:
        for lev in levels + ["all"]:
            d = med if lev == "all" else med[med.noise_ratio == lev]
            P = d.pivot_table(index=key, columns="alg", values=metric)[ALGS]
            P = pd.DataFrame((r9 if metric == "sse" else r4)(P), index=P.index, columns=ALGS)
            rk = P.rank(axis=1).mean()
            fr = stats.friedmanchisquare(*[P[a] for a in ALGS])
            ranks.append(dict(metric=metric, level=lev, blocks=len(P), **rk.to_dict(),
                              chi2=fr.statistic, p=fr.pvalue))
            ps, rr = [], []
            for a, b in PAIRS:
                # relative differences, so that functions with a large SSE do not dominate
                diff = np.log(P[a].to_numpy() / P[b].to_numpy())
                w = stats.wilcoxon(diff, zero_method="wilcox", method="approx")
                r = stats.rankdata(np.abs(diff[diff != 0])); sg = np.sign(diff[diff != 0])
                ps.append(w.pvalue)
                rr.append(dict(metric=metric, level=lev, A=a, B=b, A_lower=int((diff < 0).sum()),
                               equal=int((diff == 0).sum()), B_lower=int((diff > 0).sum()),
                               median_diff_pct=100 * (np.exp(np.median(diff)) - 1), p=w.pvalue,
                               sign=np.sign((r * sg).sum())))
            for q, x in zip(holm(ps), rr):
                x["p_holm"] = q
                x["result"] = "=" if q >= ALPHA else ("+" if x.pop("sign") < 0 else "-")
                x.pop("sign", None)
                pairs.append(x)
    save(pd.DataFrame(ranks), name + "_ranks")
    save(pd.DataFrame(pairs), name + "_pairs")

    cnt = {(lev, a): [0, 0, 0] for lev in levels for a in ALGS}
    for (lev, _, _), d in n.groupby(key):
        for x in ranksum_family({a: d[d.alg == a].sse9.to_numpy() for a in ALGS}):
            i = "+=-".index(x["result"])
            cnt[(lev, x["A"])][i] += 1; cnt[(lev, x["B"])][2 - i] += 1
    save(pd.DataFrame([dict(level=lev, alg=a, wins=c[0], ties=c[1], losses=c[2])
                       for (lev, a), c in cnt.items()]), name + "_wtl")
    ex = med.groupby(["case", "noise_ratio", "alg"]).excess.median().unstack("alg")[ALGS].reset_index()
    rho = n.groupby(key)[["sse9", "err9"]].apply(lambda d: stats.spearmanr(d.sse9, d.err9).statistic)
    rho = rho.groupby(level=["case", "noise_ratio"]).median().rename("rho").reset_index()
    save(ex.merge(rho, on=["case", "noise_ratio"]), name + "_excess")
    return med


def compare_k(fix, bic):
    """True error with the fixed K against the K chosen by BIC, paired by data set."""
    key = ["noise_ratio", "case", "realisation", "alg"]
    d = fix.merge(bic, on=key, suffixes=("_fix", "_bic"))
    rows = []
    for lev in [0.02, 0.05, 0.1, "all"]:
        ps, rr = [], []
        for a in ALGS:
            x = d[(d.alg == a) & ((d.noise_ratio == lev) | (lev == "all"))]
            q = np.log(x.err_bic.to_numpy() / x.err_fix.to_numpy())
            w = stats.wilcoxon(q, zero_method="wilcox", method="approx")
            ps.append(w.pvalue)
            rr.append(dict(level=lev, alg=a, bic_lower=int((q < 0).sum()), equal=int((q == 0).sum()),
                           fixed_lower=int((q > 0).sum()), median_change_pct=100 * (np.exp(np.median(q)) - 1)))
        rows += [{**r, "p": p, "p_holm": h} for r, p, h in zip(rr, ps, holm(ps))]
    save(pd.DataFrame(rows), "noise_bic_vs_fixed")
    k = pd.read_csv(os.path.join(RES, "noise_bic_choice.csv"))
    save(k.groupby(["case", "noise_ratio"]).K.agg(["min", "median", "max"]).reset_index(), "noise_bic_k")


def main():
    cases = {c.name: c for c in get_test_cases()}
    with open(os.path.join(RES, "main_runs.json")) as fh:
        runs = json.load(fh)

    # ------------------------------------------------ true error and effect size, main study
    rec = []
    for r in runs:
        c = cases[r["case"]]
        _, sse, err = finish(c, r["raw_x"])
        rec.append(dict(case=c.name, alg=r["alg"], run=r["run"], sse=sse, rmse_true=err))
    m = pd.DataFrame(rec)
    m.to_csv(os.path.join(RES, "true_error_main.csv"), index=False)
    rows = []
    for name, c in cases.items():
        d = m[m.case == name]
        u = finish(c, np.linspace(0, 1, c.K + 2)[1:-1])[2]
        best = d.loc[d.sse.idxmin(), "rmse_true"]
        s, e = r9(d.sse), r4(d.rmse_true)
        rho = stats.spearmanr(s, e)
        row = dict(case=name, sigma=c.sigma, uniform=u, at_best_sse=best, min_err=d.rmse_true.min(),
                   rho=rho.statistic, rho_p=rho.pvalue)
        row |= {a: d[d.alg == a].rmse_true.median() for a in ALGS}
        res = ranksum_family({a: r4(d[d.alg == a].rmse_true) for a in ALGS})
        row |= {f"{x['A']}-{x['B']}": x["result"] for x in res}
        rows.append(row)
    save(pd.DataFrame(rows), "true_error_summary")

    rows = []
    for name in cases:
        d = m[m.case == name]
        rows += [dict(case=name, **x) for x in ranksum_family({a: r9(d[d.alg == a].sse) for a in ALGS})]
    save(pd.DataFrame(rows), "effect_size")

    # ------------------------------------------------ GPU port vs CPU code
    g = pd.read_csv(os.path.join(RES, "gpu_validation_runs.csv"))
    rows = []
    for name in cases:
        for a in ALGS:
            x = r9(m[(m.case == name) & (m.alg == a)].sse); y = r9(g[(g.case == name) & (g.alg == a)].sse)
            p = ranksum(x, y)[1]
            rows.append(dict(case=name, alg=a, median_cpu=np.median(x), median_gpu=np.median(y),
                             n_cpu=len(x), n_gpu=len(y), p=p))
    v = pd.DataFrame(rows); v["p_holm"] = holm(v.p)
    save(v, "gpu_validation")

    # ------------------------------------------------ noise levels and realisations
    med = noise_stats("noise")
    bic = noise_stats("noise_bic")
    compare_k(med, bic)

    # ------------------------------------------------ larger budgets on F4
    b = pd.read_csv(os.path.join(RES, "budget_runs.csv"))
    bk = min(b.sse.min(), m[m.case == "F4"].sse.min())
    rows, prs = [], []
    for B, d in b.groupby("budget"):
        for a in ALGS:
            s = d[d.alg == a]
            rows.append(dict(budget=B, alg=a, runs=len(s), best=s.sse.min(), median=s.sse.median(),
                             q25=s.sse.quantile(.25), q75=s.sse.quantile(.75), mean=s.sse.mean(),
                             hit_rate=(s.sse <= bk * (1 + HIT_TOL)).mean(),
                             err_median=s.rmse_true.median(), best_known=bk))
        prs += [dict(budget=B, **x) for x in ranksum_family({a: r9(d[d.alg == a].sse) for a in ALGS})]
    save(pd.DataFrame(rows), "budget_summary")
    save(pd.DataFrame(prs), "budget_pairs")


if __name__ == "__main__":
    main()
