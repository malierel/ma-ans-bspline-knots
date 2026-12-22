"""All figures of the paper, produced only from files in results/.

figures/fits.pdf             data, true function, best fitted spline and its knots per test case
figures/convergence.pdf      median (IQR band) best-so-far excess SSE vs NFE, log y axis
figures/boxplots.pdf         final SSE over 30 runs
figures/knot_hist.pdf        histograms of final knot positions (function x algorithm)
figures/bias.pdf             structural-bias test: sampled coordinates and final positions
figures/bic.pdf              BIC vs K per test case
figures/extra.pdf            F4 with larger budgets; mean ranks on SSE and true error
(figures/testcases_preview.pdf is written by describe_testcases.py)
"""
from __future__ import annotations

import json
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from common import FIG, RES  # noqa: E402
from src.bspline import evaluate  # noqa: E402
from src.problem import KnotProblem  # noqa: E402
from src.testfunctions import get_test_cases  # noqa: E402

ALGS = ["MA", "ANS", "PSO", "DE"]
# categorical slots 1-4 of the validated reference palette (fixed order)
COL = {"MA": "#257de0", "ANS": "#f47230", "PSO": "#00b894", "DE": "#f2a600"}
LS = {"MA": "-", "ANS": "--", "PSO": "-.", "DE": ":"}     # secondary encoding (print / CVD)
INK, INK2, GRID = "#191919", "#666666", "#e3e3e3"
FEATURES = {"F2": [0.4, 0.75], "F3": [0.6]}               # kink / jump locations

plt.rcParams.update({
    "font.size": 9, "axes.labelsize": 9, "axes.titlesize": 9.5, "legend.fontsize": 8,
    "xtick.labelsize": 8, "ytick.labelsize": 8, "axes.edgecolor": INK2,
    "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2,
    "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
    "grid.color": GRID, "grid.linewidth": 0.6, "axes.axisbelow": True,
    "pdf.fonttype": 42, "font.family": "DejaVu Sans", "legend.frameon": False,
})


# Figures are drawn at about the printed size (text width of the paper ~6.3 in),
# so the 8-9 pt fonts stay readable after inclusion.
W = 7.0


def save(fig, name):
    os.makedirs(FIG, exist_ok=True)
    fig.savefig(os.path.join(FIG, name + ".pdf"), bbox_inches="tight")
    fig.savefig(os.path.join(FIG, name + ".png"), dpi=140, bbox_inches="tight")
    plt.close(fig)


def load():
    with open(os.path.join(RES, "main_runs.json")) as fh:
        runs = json.load(fh)
    return runs, {c.name: c for c in get_test_cases()}


def broken(xx, ff, thr=0.2):
    ff = ff.astype(float).copy()
    ff[1:][np.abs(np.diff(ff)) > thr] = np.nan
    return ff


# ------------------------------------------------------------------ fits
def fig_fits(runs, cases):
    fig, axes = plt.subplots(2, 3, figsize=(W, 4.9))
    axes = axes.ravel()
    xx = np.linspace(0, 1, 2001)
    for ax, (name, c) in zip(axes, cases.items()):
        rc = [r for r in runs if r["case"] == name]
        best = min(rc, key=lambda r: (r["sse"], ALGS.index(r["alg"])))
        winners = sorted({r["alg"] for r in rc if r["sse"] <= best["sse"] * (1 + 1e-6)}, key=ALGS.index)
        prob = KnotProblem(c.x, c.y, c.K)
        knots, t, coef, sse, _ = prob.fit(best["raw_x"])
        ax.plot(c.x, c.y, "o", ms=1.6, color="#9c9c9c", mec="none", label="noisy data", zorder=1)
        ax.plot(xx, broken(xx, c.func(xx)), "-", lw=1.0, color=INK, label="true $f$", zorder=2)
        ax.plot(xx, evaluate(xx, t, coef), "-", lw=1.6, color=COL["MA"], alpha=0.9,
                label="best fitted spline", zorder=3)
        lo, hi = ax.get_ylim()
        ax.vlines(knots, lo, lo + 0.07 * (hi - lo), color="#ec4647", lw=1.6, label="fitted knots", zorder=4)
        if c.true_knots is not None:
            ax.plot(c.true_knots, np.full(c.K, lo + 0.11 * (hi - lo)), "v", ms=5, color=INK,
                    label="true knots", zorder=4)
        ax.set_ylim(lo, hi)
        ax.set_title(f"{name}: {c.label} (K={c.K})", fontsize=8.5)
        ax.set_xlabel("$x$")
        ax.set_ylim(lo, hi + 0.30 * (hi - lo))   # head-room so the note does not touch the curves
        ax.text(0.98, 0.97, f"SSE = {sse:.4f}\nbest: {', '.join(winners)}", transform=ax.transAxes,
                ha="right", va="top", fontsize=6.5, color=INK2)
    axes[0].set_ylabel("$y$"); axes[3].set_ylabel("$y$")
    h, l = axes[4].get_legend_handles_labels()
    axes[5].axis("off")
    axes[5].legend(h, l, loc="center", fontsize=8)
    fig.tight_layout()
    save(fig, "fits")


# ------------------------------------------------------------------ convergence
def fig_convergence(cases):
    conv = pd.read_csv(os.path.join(RES, "convergence_mean.csv"))
    summ = pd.read_csv(os.path.join(RES, "summary_stats.csv"))
    best_known = summ.groupby("case")["best_known"].first()
    fig, axes = plt.subplots(2, 3, figsize=(W, 4.8))
    axes = axes.ravel()
    for k, (ax, name) in enumerate(zip(axes, cases)):
        bk = best_known[name]
        for a in ALGS:
            g = conv[(conv.case == name) & (conv.alg == a)].sort_values("nfe")
            # median and inter-quartile band: a mean - std band leaves the log axis
            # whenever the spread exceeds the mean, so it is not used here.
            m = g["median"].to_numpy() - bk
            floor = 1e-7
            ax.fill_between(g.nfe, np.maximum(g["q25"].to_numpy() - bk, floor),
                            np.maximum(g["q75"].to_numpy() - bk, floor),
                            color=COL[a], alpha=0.15, lw=0)
            ax.plot(g.nfe, np.maximum(m, floor), LS[a], color=COL[a], lw=1.6, label=a)
        ax.set_yscale("log")
        ax.set_title(f"{name}: {cases[name].label}")
        if k >= 2:
            ax.set_xlabel("evaluations (NFE)")
        if k in (0, 3):
            ax.set_ylabel("median SSE $-$ best known")
        ax.set_xticks([0, 10000, 20000]); ax.set_xticklabels(["0", "10k", "20k"])
    h, l = axes[0].get_legend_handles_labels()
    axes[5].axis("off")
    axes[5].legend(h, l, loc="center", handlelength=3.0, fontsize=8.5)
    fig.tight_layout()
    save(fig, "convergence")


# ------------------------------------------------------------------ boxplots
def fig_boxplots(runs, cases):
    fig, axes = plt.subplots(2, 3, figsize=(W, 4.6))
    axes = axes.ravel()
    for ax, name in zip(axes, cases):
        data = [[r["sse"] for r in runs if r["case"] == name and r["alg"] == a] for a in ALGS]
        bp = ax.boxplot(data, widths=0.55, patch_artist=True, showfliers=True,
                        medianprops=dict(color=INK, lw=1.4),
                        flierprops=dict(marker="o", ms=3, mfc="none", mec=INK2),
                        whiskerprops=dict(color=INK2), capprops=dict(color=INK2))
        for patch, a in zip(bp["boxes"], ALGS):
            patch.set_facecolor(COL[a]); patch.set_alpha(0.55); patch.set_edgecolor(INK2)
        ax.set_xticks(range(1, 5)); ax.set_xticklabels(ALGS)
        ax.set_title(f"{name}: {cases[name].label}")
        ax.ticklabel_format(axis="y", style="plain", useOffset=False)
        ax.yaxis.set_major_locator(matplotlib.ticker.MaxNLocator(5, steps=[1, 2, 2.5, 5, 10]))
        ax.yaxis.set_major_formatter(matplotlib.ticker.FormatStrFormatter("%g"))
    axes[0].set_ylabel("final SSE (30 runs)"); axes[3].set_ylabel("final SSE (30 runs)")
    axes[5].axis("off")
    fig.tight_layout()
    save(fig, "boxplots")


# ------------------------------------------------------------------ knot histograms
def fig_knot_hist(cases):
    h = pd.read_csv(os.path.join(RES, "knot_histograms.csv"))
    fig, axes = plt.subplots(len(cases), 4, figsize=(W, 7.6), sharex=True)
    for i, name in enumerate(cases):
        ymax = h[h.case == name]["count"].max() * 1.08
        for j, a in enumerate(ALGS):
            ax = axes[i, j]
            g = h[(h.case == name) & (h.alg == a)]
            ax.bar(g.bin_lo, g["count"], width=g.bin_hi - g.bin_lo, align="edge",
                   color=COL[a], edgecolor="white", linewidth=0.5)
            for v in FEATURES.get(name, []):
                ax.axvline(v, color=INK, lw=0.8, ls=":")
            if cases[name].true_knots is not None:
                for v in cases[name].true_knots:
                    ax.axvline(v, color=INK, lw=0.8, ls="--")
            ax.set_ylim(0, ymax)
            ax.grid(axis="x", visible=False)
            if i == 0:
                ax.set_title(a, color=INK)
            if j == 0:
                ax.set_ylabel(f"{name}\ncount")
            if i == len(cases) - 1:
                ax.set_xlabel("knot position")
    fig.tight_layout()
    save(fig, "knot_hist")


# ------------------------------------------------------------------ structural bias
def fig_bias():
    h = pd.read_csv(os.path.join(RES, "bias_sample_hist.csv"))
    fin = pd.read_csv(os.path.join(RES, "bias_final_positions.csv"))
    fig, axes = plt.subplots(2, 4, figsize=(W, 3.8), sharex=True)
    for j, a in enumerate(ALGS):
        g = h[h.alg == a]
        dens = g["count"] / g["count"].sum() / (g.bin_hi - g.bin_lo)
        ax = axes[0, j]
        ax.bar(g.bin_lo, dens, width=g.bin_hi - g.bin_lo, align="edge", color=COL[a],
               edgecolor="white", linewidth=0.5)
        ax.axhline(1.0, color=INK, lw=0.8, ls="--")
        ax.set_title(a)
        ax.set_yscale("log")
        ax.yaxis.set_major_locator(matplotlib.ticker.FixedLocator([0.1, 0.2, 0.5, 1, 2, 5, 10, 20]))
        ax.yaxis.set_major_formatter(matplotlib.ticker.FormatStrFormatter("%g"))
        ax.yaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
        ax.grid(axis="x", visible=False)
        X = fin[fin.alg == a][[c for c in fin.columns if c.startswith("x")]].to_numpy().ravel()
        ax = axes[1, j]
        ax.hist(X, bins=np.linspace(0, 1, 21), density=True, color=COL[a], edgecolor="white", linewidth=0.5)
        ax.axhline(1.0, color=INK, lw=0.8, ls="--")
        ax.set_xlabel("coordinate value")
        ax.grid(axis="x", visible=False)
    axes[0, 0].set_ylabel("density of all\nsampled coordinates")
    axes[1, 0].set_ylabel("density of final\nbest coordinates")
    fig.tight_layout()
    save(fig, "bias")


# ------------------------------------------------------------------ BIC
def fig_bic(cases):
    path = os.path.join(RES, "bic_summary.csv")
    if not os.path.exists(path):
        return
    s = pd.read_csv(path)
    fig, axes = plt.subplots(2, 3, figsize=(W, 4.4))
    axes = axes.ravel()
    for k, (ax, name) in enumerate(zip(axes, cases)):
        g = s[s.case == name].sort_values("K")
        ax.plot(g.K, g.BIC, "-o", color=COL["MA"], lw=1.6, ms=3.5, label="BIC")
        kb = g.loc[g.BIC.idxmin()]
        ax.plot([kb.K], [kb.BIC], "o", ms=9, mfc="none", mec="#ec4647", mew=1.6)
        ax.axvline(cases[name].K, color=INK2, lw=0.8, ls=":")
        ax.set_title(f"{name}: BIC min at K = {int(kb.K)}")
        ax.xaxis.set_major_locator(matplotlib.ticker.MultipleLocator(2))
        if k >= 2:
            ax.set_xlabel("interior knots K")
    axes[0].set_ylabel("BIC"); axes[3].set_ylabel("BIC")
    axes[5].axis("off")
    fig.tight_layout()
    save(fig, "bic")


# ------------------------------------------------------------------ extra experiments
def fig_extra():
    """(a) F4 with larger budgets, (b) mean ranks on SSE and on the error to the true function."""
    b = pd.read_csv(os.path.join(RES, "budget_summary.csv"))
    r = pd.read_csv(os.path.join(RES, "noise_ranks.csv"))
    r = r[r.level == "all"].set_index("metric")
    rb = pd.read_csv(os.path.join(RES, "noise_bic_ranks.csv"))
    rb = rb[rb.level == "all"].set_index("metric")
    fig, (ax, ax2) = plt.subplots(1, 2, figsize=(W, 2.9), gridspec_kw={"width_ratios": [1.15, 1]})
    for a in ALGS:
        d = b[b.alg == a].sort_values("budget")
        ax.fill_between(d.budget, d.q25, d.q75, color=COL[a], alpha=0.14, lw=0)
        ax.plot(d.budget, d["median"], LS[a], color=COL[a], lw=1.8, marker="o", ms=4, label=a)
    ax.axhline(b.best_known.iloc[0], color=INK2, lw=0.9, ls=(0, (2, 2)))
    ax.text(b.budget.min(), b.best_known.iloc[0] + 0.001, "best known", fontsize=7, color=INK2, va="bottom")
    ax.set_xscale("log")
    ax.set_xticks(sorted(b.budget.unique())); ax.minorticks_off()
    ax.set_xticklabels([f"{v // 1000}k" for v in sorted(b.budget.unique())])
    ax.set_xlabel("evaluations (NFE)"); ax.set_ylabel("final SSE on F4")
    ax.set_title("(a) larger budgets on F4", fontsize=8.5)
    for a in ALGS:
        y = [r.loc["sse", a], r.loc["err", a], rb.loc["err", a]]
        ax2.plot([0, 1, 2], y, LS[a], color=COL[a], lw=1.8, marker="o", ms=5)
        ax2.text(-0.06, y[0], f"{a} {y[0]:.2f}", ha="right", va="center", fontsize=7.5, color=INK)
        ax2.text(2.08, y[2] + {"MA": 0.05, "PSO": -0.03}.get(a, 0), f"{y[2]:.2f} {a}", ha="left", va="center", fontsize=7.5, color=INK)
    ax2.set_xlim(-0.95, 2.95); ax2.invert_yaxis(); ax2.grid(False)
    ax2.set_xticks([0, 1, 2]); ax2.set_xticklabels(["SSE\nfixed K", "true error\nfixed K", "true error\nK by BIC"], fontsize=7)
    ax2.set_ylabel("mean rank (1 = best)")
    ax2.set_title("(b) 150 noisy data sets", fontsize=8.5)
    fig.legend(*ax.get_legend_handles_labels(), loc="lower center", ncol=4, bbox_to_anchor=(0.5, -0.06))
    fig.tight_layout()
    save(fig, "extra")


def main():
    runs, cases = load()
    fig_fits(runs, cases)
    fig_convergence(cases)
    fig_boxplots(runs, cases)
    fig_knot_hist(cases)
    fig_bias()
    fig_bic(cases)
    fig_extra()
    print("figures written to", FIG)


if __name__ == "__main__":
    main()
