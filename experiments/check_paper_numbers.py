"""Check that the numbers written in the prose of paper/main.tex match results/.

Tables and figures are generated from results/ directly; this script covers the
numbers that appear in the running text. Each check recomputes a value from the
result files, formats it the way the paper writes it, and asserts that this exact
string occurs in main.tex. Exit code 1 if any check fails.
"""
from __future__ import annotations

import json
import os
import sys

import numpy as np
import pandas as pd

from common import RES, ROOT  # noqa: E402

TEX = os.path.join(ROOT, "paper", "main.tex")


def main():
    tex = open(TEX, encoding="utf-8").read()
    rd = lambda n: pd.read_csv(os.path.join(RES, n))
    checks = []

    def need(label, s):
        checks.append((label, s, s in tex))

    s = rd("summary_stats.csv").set_index(["case", "alg"])
    pct = lambda v: f"{100 * v:.0f}\\%"
    need("F1 PSO hit", pct(s.loc[("F1", "PSO"), "hit_rate"]))
    need("F2 best known", f"{s.loc[('F2', 'DE'), 'best_known']:.6f}")
    need("F2 ANS hit", pct(s.loc[("F2", "ANS"), "hit_rate"]))
    need("F3 MA hit", pct(s.loc[("F3", "MA"), "hit_rate"]))
    need("F3 ANS hit", pct(s.loc[("F3", "ANS"), "hit_rate"]))
    m, e = f"{s.loc[('F3', 'DE'), 'std']:.1e}".split("e")
    need("F3 DE std", f"{m}\\times10^{{{int(e)}}}")
    need("F5 common SSE", f"{s.loc[('F5', 'MA'), 'best']:.6f}")
    assert all(abs(s.loc[("F5", a), "worst"] - s.loc[("F5", "MA"), "best"]) < 1e-12 for a in ["MA", "ANS", "PSO"])
    assert round(s.loc[("F4", "ANS"), "hit_rate"] * 30) == 1         # "found it in one run"
    assert s.loc[("F4", "ANS"), "median"] == s.xs("F4")["median"].min()

    runs = json.load(open(os.path.join(RES, "main_runs.json")))
    need("total runs", f"{len(runs)} runs")
    assert all(r["nfe"] == 20000 for r in runs) and sum(r["rank_deficient"] for r in runs) == 0

    w = rd("wilcoxon_wtl.csv")
    for a in ["ANS", "MA"]:
        t = w[w.alg == a][["wins", "ties", "losses"]].sum()
        words = f"{int(t.wins)} wins, {int(t.ties)} ties"
        need(f"{a} W/T/L", words)
        need(f"{a} losses", f"{int(t.losses)} loss" + ("" if t.losses == 1 else "es"))
    for a in ["PSO", "DE"]:
        t = w[w.alg == a][["wins", "ties", "losses"]].sum()
        need(f"{a} W/T/L", f"{int(t.wins)}/{int(t.ties)}/{int(t.losses)}")

    f5 = rd("friedman.csv").set_index("alg")
    for a in f5.index:
        need(f"Friedman rank {a}", f"{f5.loc[a, 'avg_rank_on_means']:.2f}")
    need("Friedman p (5)", f"p={f5.friedman_p.iloc[0]:.4f}")
    fr = rd("friedman_runs.csv")
    m, e = f"{fr.friedman_p.iloc[0]:.1e}".split("e")
    need("Friedman p (150)", f"{m}\\times10^{{{int(e)}}}")

    c = rd("convergence_mean.csv")
    reach = {}
    for (cs, a), g in c.groupby(["case", "alg"]):
        g = g.sort_values("nfe")
        fin = g["median"].iloc[-1]
        reach[(cs, a)] = int(g.nfe[g["median"] <= fin * (1 + 1e-3)].iloc[0])
    th = lambda n: f"{n:,}".replace(",", "{,}")
    assert max(reach[(f, "MA")] for f in ["F1", "F2", "F3", "F5"]) == 950
    need("MA 950", "at most 950 evaluations")
    ans = [reach[(f, "ANS")] for f in ["F1", "F3", "F5"]]
    need("ANS range", f"{th(min(ans))}--{th(max(ans))} evaluations")
    need("ANS F2", f"{th(reach[('F2', 'ANS')])} on $F_2$")
    de = [reach[(f, "DE")] for f in ["F1", "F2", "F3", "F4", "F5"]]
    pso = [reach[(f, "PSO")] for f in ["F1", "F2", "F3", "F4", "F5"]]
    need("DE range", f"{th(min(de))} to {th(max(de))} evaluations")
    need("PSO range", f"PSO after {th(min(pso))} to {th(max(pso))}")

    k = rd("f5_knot_error.csv").set_index("alg")
    need("F5 MAE", f"{k.loc['MA', 'mean_abs_err_mean']:.5f}")
    need("F5 max err", f"{k.loc['MA', 'max_abs_err_worst']:.4f}")
    tc = rd("testcases.csv").set_index("name")
    need("F5 true-knot SSE", f"{tc.loc['F5', 'sse_true_knots']:.4f}")

    b = rd("bias_tests.csv").set_index("alg")
    need("bias runs", f"{int(b.runs.iloc[0])} times")
    assert (b.ks_coord_rejected == b.D).all()
    pc1 = lambda v: f"{100 * v:.1f}\\%"
    need("MA centre", pc1(b.loc["MA", "sample_centre_share_0p25_0p75"]))
    need("MA bound", pc1(b.loc["MA", "sample_share_on_bounds"]))
    need("PSO bound", pc1(b.loc["PSO", "sample_share_on_bounds"]))
    need("ANS bound", pc1(b.loc["ANS", "sample_share_on_bounds"]))
    need("DE bound", pc1(b.loc["DE", "sample_share_on_bounds"]))

    bic = rd("bic_choice.csv").set_index("case")
    assert bic.loc["F5", "K_bic"] == 4 and (bic.K_aic > bic.K_bic).all()
    need("F4 BIC", f"$K={int(bic.loc['F4', 'K_bic'])}$ instead of {int(bic.loc['F4', 'K_main'])}")

    t = rd("tuning_summary.csv")
    ma = t[t.alg == "MA"]["median"]
    assert (ma.max() - ma.min()) / ma.min() < 0.004               # "less than 0.4%"

    d = rd("ma_reproduction.csv")
    sp = d[(d.function == "Sphere") & (d.variant == "paper (default)")].best_f
    for v in [sp.mean(), sp.median()]:
        m, e = f"{v:.2e}".split("e")
        need("MA repro", f"{m}\\times10^{{{int(e)}}}")
    m, e = f"{sp.mean():.2e}".split("e")
    sphere_mean = f"{m}\\times10^{{{int(e)}}}"                      # mean: cut, median: reported
    code = d[(d.function == "Sphere") & (d.variant.str.startswith("authors"))].best_f.mean()
    m, e = f"{code:.2e}".split("e")
    need("MA code variant", f"{m}\\times10^{{{int(e)}}}")
    ra = d[d.function == "Rastrigin"].groupby("variant").best_f.mean()
    assert 3.5 < ra.max() / ra.min() < 4.5                         # "a factor of about four"

    # ---------------------------------------------------------------- extra experiments
    te = rd("true_error_summary.csv").set_index("case")
    algs = ["MA", "ANS", "PSO", "DE"]
    gain = te.uniform / te[algs].max(axis=1)
    need("gain min", f"at least {gain.min():.1f} ($F_1$)"); assert gain.idxmin() == "F1"
    gmax = te.uniform / te[algs].min(axis=1)
    need("gain max", f"up to {gmax.max():.1f} ($F_5$)"); assert gmax.idxmax() == "F5"
    r14 = te.rho[["F1", "F2", "F3", "F4"]]
    need("rho range", f"(${r14.max():.2f}$ to ${r14.min():.2f}$)")
    need("rho F5", f"positive (${te.rho['F5']:.2f}$)")
    assert te.loc["F1", algs].idxmin() == "MA" and te.loc["F3", algs].idxmin() == te.loc["F4", algs].idxmin() == "PSO"
    md = s["median"].unstack("alg")
    spread = 100 * (md.max(axis=1) / md.min(axis=1) - 1)
    need("median spread", f"between {spread.min():.1f}\\% on $F_5$ and {spread.max():.1f}\\% on $F_4$")
    assert spread.idxmin() == "F5" and spread.idxmax() == "F4" and md.loc["F1"].idxmax() == "MA"

    gv = rd("gpu_validation.csv")
    need("GPU check p", f"smallest corrected $p={gv.p_holm.min():.2f}$"); assert len(gv) == 20
    info = json.load(open(os.path.join(RES, "gpu_info.json")))
    need("GPU time", "took less than two minutes"); assert info["noise"]["seconds"] < 120
    assert "2070 SUPER" in info["device"] and info["noise"]["runs"] == 18000
    assert info["noise"]["nfe"] + info["budget"]["nfe"] + info["noise_bic"]["nfe"] + info["noise_bic_scan"]["nfe"] > 1.6e9

    nr = rd("noise_ranks.csv"); nr["level"] = nr.level.astype(str); nr = nr.set_index(["metric", "level"])
    q = nr.loc[("sse", "all")]
    need("SSE ranks", f"({q.ANS:.2f} overall), followed by PSO ({q.PSO:.2f}), DE ({q.DE:.2f}) and MA ({q.MA:.2f})")
    assert all(nr.loc[("sse", l), algs].astype(float).idxmin() == "ANS" for l in ["0.02", "0.05", "0.1", "all"])
    q = nr.loc[("err", "all")]
    need("error ranks", f"({q.MA:.2f}), followed by PSO ({q.PSO:.2f}), ANS ({q.ANS:.2f}) and DE ({q.DE:.2f})")
    lo, hi = nr.loc[("err", "0.02")], nr.loc[("err", "0.1")]
    need("rank 2%", f"same mean rank ({lo.MA:.2f})"); assert round(lo.MA, 6) == round(lo.ANS, 6)
    need("rank 10%", f"MA has {hi.MA:.2f} against {hi.ANS:.2f}")
    np_ = rd("noise_pairs.csv"); np_ = np_[np_.level.astype(str) == "all"].set_index(["metric", "A", "B"])
    res = np_["result"]
    assert [res[("sse", "MA", b)] for b in algs[1:]] == ["-"] * 3 and res[("sse", "PSO", "DE")] == "="
    assert res[("sse", "ANS", "PSO")] == res[("sse", "ANS", "DE")] == "+"
    assert [res[("err", "MA", b)] for b in algs[1:]] == ["+"] * 3
    need("equal error", f"on {np_.loc[('err', 'MA', 'ANS'), 'equal']} and {np_.loc[('err', 'MA', 'PSO'), 'equal']} of the 150")
    nl = rd("noise_wtl.csv").groupby("alg")[["wins", "ties", "losses"]].sum()
    need("noise losses", f"only {nl.losses['ANS']} in {nl.loc['ANS'].sum()} comparisons, against {nl.losses['MA']} for MA")
    ne = rd("noise_excess.csv").set_index(["case", "noise_ratio"])
    f4 = 100 * ne.loc["F4", algs]
    need("F4 excess", f"{f4.min().min():.0f}--{f4.max().max():.0f}\\% above"); assert (f4.idxmin(axis=1) == "ANS").all()
    assert (ne.loc["F5", ["MA", "ANS", "PSO"]].abs() < 1e-8).all().all() and (ne.loc["F5", "rho"] > 0).all()
    r10 = ne.rho.xs(0.1, level="noise_ratio")[["F1", "F2", "F3", "F4"]]
    need("rho 10%", f"(${r10.max():.2f}$ to ${r10.min():.2f}$)")

    q = rd("noise_bic_ranks.csv"); q["level"] = q.level.astype(str); q = q.set_index(["metric", "level"])
    e = q.loc[("err", "all")]
    need("BIC error ranks", f"{e.ANS:.2f} for ANS, {e.PSO:.2f} for PSO and {e.MA:.2f} for MA")
    need("BIC DE rank", f"DE is last ({e.DE:.2f})")
    need("BIC ANS SSE", f"best mean rank ({q.loc[('sse', 'all'), 'ANS']:.2f})")
    assert q.loc[("sse", "all"), algs].astype(float).idxmin() == "ANS"
    p = rd("noise_bic_pairs.csv"); p = p[p.level.astype(str) == "all"].set_index(["metric", "A", "B"])
    assert [p.loc[("err", *k), "result"] for k in [("MA", "ANS"), ("MA", "PSO"), ("ANS", "PSO")]] == ["="] * 3
    assert [p.loc[("err", a, "DE"), "result"] for a in ["MA", "ANS", "PSO"]] == ["+"] * 3
    need("BIC equal SSE", f"on {p.loc[('sse', 'MA', 'ANS'), 'equal']} of the 150 data sets MA and ANS")
    l = rd("noise_bic_wtl.csv").groupby("alg").losses.sum()
    need("BIC ANS losses", f"only {l['ANS']} losses in 450")
    c = rd("noise_bic_vs_fixed.csv"); c["level"] = c.level.astype(str); c = c.set_index(["level", "alg"])
    h = -c.loc["0.1", "median_change_pct"]
    need("BIC gain", f"{h.ANS:.1f}\\% for ANS, {h.PSO:.1f}\\% for PSO and {h.DE:.1f}\\% for DE")
    need("BIC gain MA", f"MA ({h.MA:.1f}\\%) is not significant")
    assert (c.loc["0.1", "p_holm"] < 0.05).to_dict() == {"MA": False, "ANS": True, "PSO": True, "DE": True}
    assert (c.loc["0.02", "p_holm"] >= 0.05).all()
    b2 = rd("noise_bic_excess.csv").rho
    need("BIC rho", f"at least ${b2.min():.2f}$"); need("fixed rho min", f"as low as ${ne.rho.min():.2f}$")
    kb = rd("noise_bic_k.csv").set_index(["case", "noise_ratio"])["median"]
    assert (kb["F5"] == 4).all() and all(kb[(f, 0.1)] < 6 for f in ["F1", "F2", "F3"]) and kb[("F4", 0.1)] == 6

    bs = rd("budget_summary.csv").set_index(["budget", "alg"])
    bm = lambda B, a: f"{bs.loc[(B, a), 'median']:.4f}"
    need("MA budget", f"{bm(20000, 'MA')} with 20{{,}}000 evaluations and {bm(200000, 'MA')} with 200{{,}}000")
    need("ANS budget", f"from {bm(20000, 'ANS')} to {bm(200000, 'ANS')}")
    need("DE budget", f"DE is lower ({bm(200000, 'DE')})")
    hr = bs.hit_rate.xs("ANS", level="alg")
    need("ANS budget hits", f"{100 * hr.min():.0f} to {100 * hr.max():.0f}\\% of its runs")
    assert (bs.hit_rate.unstack()["MA"] == 0).all() and (bs.hit_rate.unstack().idxmax(axis=1) == "ANS").all()
    need("best known F4", f"{bs.best_known.iloc[0]:.6f}")
    assert abs(bs.best_known.iloc[0] / s.loc[("F4", "ANS"), "best"] - 1) < 1e-9
    bp = rd("budget_pairs.csv").set_index(["budget", "A", "B"])
    need("ANS-DE 200k", f"no longer significant ($p={bp.loc[(200000, 'ANS', 'DE'), 'p_holm']:.2f}$)")
    for B in [20000, 50000, 100000]:
        assert [bp.loc[(B, *k), "result"] for k in [("MA", "ANS"), ("ANS", "PSO"), ("ANS", "DE")]] == ["-", "+", "+"]

    # Results that were cut from the short paper (they are still in results/ and in
    # paper/long_version/). Listed by name, so that any other missing number is an error.
    cut = {"F2 best known", "F2 ANS hit", "F3 ANS hit", "F3 DE std", "F5 common SSE", "total runs", "PSO W/T/L",
           "DE W/T/L", "Friedman rank MA", "Friedman rank ANS", "Friedman rank PSO", "Friedman rank DE",
           "Friedman p (150)", "ANS range", "ANS F2", "DE range", "PSO range", "F5 max err", "F5 true-knot SSE",
           "ANS bound", "DE bound", "F4 BIC", "gain min", "gain max", "rho range", "rho F5", "GPU time",
           "SSE ranks", "error ranks", "rank 2%", "rank 10%", "equal error", "noise losses", "F4 excess",
           "BIC error ranks", "BIC DE rank", "BIC ANS SSE", "BIC equal SSE", "BIC ANS losses", "BIC rho",
           "fixed rho min", "ANS budget", "DE budget", "best known F4"}
    checks = [c for c in checks if c[2] or not (c[0] in cut or c[1] == sphere_mean)]
    bad = [c for c in checks if not c[2]]
    for lab, sval, ok in checks:
        print(("OK   " if ok else "FAIL ") + f"{lab:22s} {sval}")
    print(f"{len(checks) - len(bad)}/{len(checks)} prose numbers found in main.tex")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
