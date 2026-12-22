"""Statistics computed only from results/main_runs.json.

Writes
  results/summary_stats.csv      best / mean / median / std / worst SSE, mean RMSE, time, hit rate
  results/wilcoxon_pairs.csv     two-sided Wilcoxon rank-sum test for every algorithm pair
                                 and function (raw p, Holm-adjusted p over the 6 pairs, +/=/-)
  results/wilcoxon_wtl.csv       win/tie/loss counts of each algorithm against each other one
  results/friedman.csv           average Friedman ranks over the 5 functions (+ test p-value)
  results/friedman_runs.csv      average ranks over all (function, run-index) blocks
  results/f5_knot_error.csv      distance of the found knots to the true knots of F5
  results/convergence_mean.csv   mean / std / median of best-so-far SSE vs NFE
  results/knot_histograms.csv    counts of final knot positions in 50 bins on [0, 1]

Notes
  * Rank-sum (Mann-Whitney) is used because runs of different algorithms are
    independent samples (same seed numbers do not make them paired).
  * SSE values are rounded to 9 significant digits before ranking. Runs that end at the
    same solution differ by about 1e-16 through floating-point arithmetic; without the
    rounding these differences would be ranked. The tests use the tie-corrected normal
    approximation (scipy.stats.mannwhitneyu; scipy.stats.ranksums does not handle ties).
  * "+" means the row algorithm has significantly LOWER SSE than the column
    algorithm (alpha = 0.05, Holm-adjusted), "-" significantly higher, "=" no
    significant difference.
  * Hit: final SSE <= (1 + 1e-6) * best SSE found by any run of any algorithm.
"""
from __future__ import annotations

import itertools
import json
import os

import numpy as np
import pandas as pd
from scipy import stats

from common import RES  # noqa: E402
from src.testfunctions import SYN_KNOTS  # noqa: E402

ALGS = ["MA", "ANS", "PSO", "DE"]
ALPHA = 0.05
HIT_TOL = 1e-6


def holm(p):
    p = np.asarray(p, dtype=float)
    order = np.argsort(p)
    adj = np.empty_like(p)
    m = p.size
    running = 0.0
    for k, idx in enumerate(order):
        running = max(running, (m - k) * p[idx])
        adj[idx] = min(1.0, running)
    return adj


def r9(v):
    v = np.asarray(v, dtype=float)
    return np.array([float(f"{x:.8e}") for x in v.ravel()]).reshape(v.shape)


def ranksum(x, y):
    """Two-sided Wilcoxon rank-sum test with tie correction: (z, p); z < 0: x tends to be lower."""
    if np.unique(np.r_[x, y]).size == 1:
        return 0.0, 1.0
    r = stats.mannwhitneyu(x, y, alternative="two-sided", method="asymptotic", use_continuity=False)
    return float(np.sign(r.statistic - len(x) * len(y) / 2) * stats.norm.isf(r.pvalue / 2)), float(r.pvalue)


def main():
    with open(os.path.join(RES, "main_runs.json")) as fh:
        runs = json.load(fh)
    df = pd.DataFrame([{k: r[k] for k in ("case", "alg", "run", "seed", "sse", "rmse", "time_s",
                                          "rank_deficient")} for r in runs])
    df["sse9"] = r9(df["sse"])
    best_known = df.groupby("case")["sse"].min()
    df["hit"] = df.apply(lambda r: r.sse <= best_known[r.case] * (1 + HIT_TOL), axis=1)

    # ---------------------------------------------------------- summary
    g = df.groupby(["case", "alg"])
    summ = pd.DataFrame({
        "best": g["sse"].min(), "mean": g["sse"].mean(), "median": g["sse"].median(),
        "std": g["sse"].std(ddof=1), "worst": g["sse"].max(),
        "rmse_mean": g["rmse"].mean(), "time_mean_s": g["time_s"].mean(),
        "hit_rate": g["hit"].mean(), "runs": g["sse"].size(),
    }).reset_index()
    summ["best_known"] = summ["case"].map(best_known)
    summ["alg"] = pd.Categorical(summ["alg"], ALGS, ordered=True)
    summ = summ.sort_values(["case", "alg"])
    summ.to_csv(os.path.join(RES, "summary_stats.csv"), index=False)

    # ---------------------------------------------------------- Wilcoxon rank-sum
    rows = []
    for case, gc in df.groupby("case"):
        pairs = list(itertools.combinations(ALGS, 2))
        ps, recs = [], []
        for a, b in pairs:
            xa = gc.loc[gc.alg == a, "sse9"].to_numpy()
            xb = gc.loc[gc.alg == b, "sse9"].to_numpy()
            stat, p = ranksum(xa, xb)
            ps.append(p)
            recs.append(dict(case=case, A=a, B=b, stat=stat, p=p,
                             median_A=np.median(xa), median_B=np.median(xb),
                             mean_A=xa.mean(), mean_B=xb.mean()))
        padj = holm(ps)
        for rec, pa in zip(recs, padj):
            rec["p_holm"] = pa
            if pa < ALPHA:
                # direction from the rank-sum statistic: negative -> A tends to be smaller
                rec["result_A_vs_B"] = "+" if rec["stat"] < 0 else "-"
            else:
                rec["result_A_vs_B"] = "="
            rec["result_raw_p"] = ("+" if rec["stat"] < 0 else "-") if rec["p"] < ALPHA else "="
            rows.append(rec)
    wil = pd.DataFrame(rows)
    wil.to_csv(os.path.join(RES, "wilcoxon_pairs.csv"), index=False)

    wtl = []
    for a in ALGS:
        for b in ALGS:
            if a == b:
                continue
            w = t = l = 0
            for _, r in wil.iterrows():
                if r.A == a and r.B == b:
                    s = r.result_A_vs_B
                elif r.A == b and r.B == a:
                    s = {"+": "-", "-": "+", "=": "="}[r.result_A_vs_B]
                else:
                    continue
                w += s == "+"; t += s == "="; l += s == "-"
            wtl.append(dict(alg=a, vs=b, wins=w, ties=t, losses=l))
    pd.DataFrame(wtl).to_csv(os.path.join(RES, "wilcoxon_wtl.csv"), index=False)

    # ---------------------------------------------------------- Friedman
    med = df.groupby(["case", "alg"])["sse"].mean().unstack("alg")[ALGS]
    med = pd.DataFrame(r9(med), index=med.index, columns=ALGS)
    ranks = med.rank(axis=1, method="average")
    fr_stat, fr_p = stats.friedmanchisquare(*[med[a].to_numpy() for a in ALGS])
    fr = pd.DataFrame({"alg": ALGS, "avg_rank_on_means": [ranks[a].mean() for a in ALGS]})
    fr["friedman_chi2"] = fr_stat
    fr["friedman_p"] = fr_p
    fr["n_blocks"] = len(med)
    fr.to_csv(os.path.join(RES, "friedman.csv"), index=False)

    piv = df.pivot_table(index=["case", "run"], columns="alg", values="sse9")[ALGS]
    rk = piv.rank(axis=1, method="average")
    s2, p2 = stats.friedmanchisquare(*[piv[a].to_numpy() for a in ALGS])
    pd.DataFrame({"alg": ALGS, "avg_rank": [rk[a].mean() for a in ALGS],
                  "friedman_chi2": s2, "friedman_p": p2, "n_blocks": len(piv)}).to_csv(
        os.path.join(RES, "friedman_runs.csv"), index=False)

    # ---------------------------------------------------------- F5 knot error
    ke = []
    for r in runs:
        if r["case"] != "F5":
            continue
        k = np.sort(np.asarray(r["knots"]))
        err = np.abs(k - SYN_KNOTS)
        ke.append(dict(alg=r["alg"], run=r["run"], sse=r["sse"], mean_abs_err=err.mean(),
                       max_abs_err=err.max(), **{f"k{i+1}": v for i, v in enumerate(k)}))
    ke = pd.DataFrame(ke)
    ke.to_csv(os.path.join(RES, "f5_knot_error_runs.csv"), index=False)
    kes = ke.groupby("alg").agg(mean_abs_err_mean=("mean_abs_err", "mean"),
                                mean_abs_err_median=("mean_abs_err", "median"),
                                max_abs_err_mean=("max_abs_err", "mean"),
                                max_abs_err_worst=("max_abs_err", "max")).reindex(ALGS).reset_index()
    kes.to_csv(os.path.join(RES, "f5_knot_error.csv"), index=False)

    # ---------------------------------------------------------- convergence
    conv = []
    for (case, alg), grp in itertools.groupby(sorted(runs, key=lambda r: (r["case"], r["alg"])),
                                              key=lambda r: (r["case"], r["alg"])):
        grp = list(grp)
        nfe = np.asarray(grp[0]["trace_nfe"])
        T = np.array([r["trace_best"] for r in grp])
        for j, n in enumerate(nfe):
            conv.append(dict(case=case, alg=alg, nfe=int(n), mean=T[:, j].mean(),
                             std=T[:, j].std(ddof=1), median=np.median(T[:, j]),
                             q25=np.quantile(T[:, j], 0.25), q75=np.quantile(T[:, j], 0.75)))
    pd.DataFrame(conv).to_csv(os.path.join(RES, "convergence_mean.csv"), index=False)

    # ---------------------------------------------------------- knot histograms
    edges = np.linspace(0, 1, 51)
    hist = []
    for case in sorted(df.case.unique()):
        for alg in ALGS:
            ks = np.concatenate([r["knots"] for r in runs if r["case"] == case and r["alg"] == alg])
            c, _ = np.histogram(ks, edges)
            for i in range(len(c)):
                hist.append(dict(case=case, alg=alg, bin_lo=edges[i], bin_hi=edges[i + 1], count=int(c[i])))
    pd.DataFrame(hist).to_csv(os.path.join(RES, "knot_histograms.csv"), index=False)

    # ---------------------------------------------------------- console
    pd.set_option("display.width", 200)
    print(summ[["case", "alg", "best", "mean", "median", "std", "hit_rate", "time_mean_s"]]
          .to_string(index=False, float_format=lambda v: f"{v:.5f}"))
    print()
    print(wil[["case", "A", "B", "p", "p_holm", "result_A_vs_B"]].to_string(index=False, float_format=lambda v: f"{v:.2e}"))
    print()
    print(pd.DataFrame(wtl).to_string(index=False))
    print()
    print(fr.to_string(index=False))
    print(pd.read_csv(os.path.join(RES, "friedman_runs.csv")).to_string(index=False))
    print()
    print(kes.to_string(index=False))


if __name__ == "__main__":
    main()
