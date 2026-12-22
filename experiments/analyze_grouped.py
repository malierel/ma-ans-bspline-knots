"""Pooled tests of the noise studies that respect the reuse of noise samples.

gpu_experiments.py draws 10 noise samples per function and scales each of them to the
three noise levels. The 150 data sets therefore form 50 independent groups (function,
realisation) of three related data sets. Here the medians per data set are averaged on
the log scale (geometric mean) over the three levels, and the Friedman test and the
Holm-corrected Wilcoxon signed-rank tests are applied to the 50 groups. As a sensitivity
check the pair tests are repeated on the mean ranks of each group (p_holm_ranks).

Reads  noise_medians.csv, noise_bic_medians.csv
Writes noise_grouped_pairs.csv, noise_grouped_friedman.csv
"""
from __future__ import annotations

import os

import numpy as np
import pandas as pd
from scipy import stats

from analyze import ALGS, ALPHA, holm, r9
from analyze_extra import PAIRS, r4, save
from common import RES

GROUP = ["case", "realisation"]


def signed_rank(d):
    d = np.where(np.abs(d) < 1e-12, 0.0, d)       # differences that are only rounding noise
    return stats.wilcoxon(d, zero_method="wilcox", method="approx").pvalue


def main():
    pairs, fried = [], []
    for study, k in [("noise", "fixed"), ("noise_bic", "BIC")]:
        med = pd.read_csv(os.path.join(RES, study + "_medians.csv"))
        for metric, rnd in [("sse", r9), ("err", r4)]:
            P = med.pivot(index=["noise_ratio"] + GROUP, columns="alg", values=metric)[ALGS]
            P = pd.DataFrame(rnd(P), index=P.index, columns=ALGS)
            G = np.log(P).groupby(level=GROUP).mean()
            R = P.rank(axis=1).groupby(level=GROUP).mean()
            assert len(G) == 50
            fr = stats.friedmanchisquare(*[G[a].round(12) for a in ALGS])
            fried.append(dict(K=k, metric=metric, groups=len(G), chi2=fr.statistic, p=fr.pvalue))
            ds = [(G[a] - G[b]).to_numpy() for a, b in PAIRS]
            q = holm([signed_rank(d) for d in ds])
            qr = holm([signed_rank((R[a] - R[b]).to_numpy()) for a, b in PAIRS])
            for (a, b), d, p, s in zip(PAIRS, ds, q, qr):
                # sign from the signed ranks, as in analyze_extra.py
                nz = d[np.abs(d) >= 1e-12]
                w = (stats.rankdata(np.abs(nz)) * np.sign(nz)).sum()
                pairs.append(dict(K=k, metric=metric, A=a, B=b, mean_change_pct=100 * (np.exp(d.mean()) - 1),
                                  p_holm=p, result="=" if p >= ALPHA else ("+" if w < 0 else "-"),
                                  p_holm_ranks=s))
    save(pd.DataFrame(pairs), "noise_grouped_pairs")
    save(pd.DataFrame(fried), "noise_grouped_friedman")


if __name__ == "__main__":
    main()
