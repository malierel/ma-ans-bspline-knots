# Decisions and assumptions log

## Stage 1: problem
- Fitness = SSE of the linear least-squares quadratic B-spline (numpy.linalg.lstsq, rcond 1e-12); RMSE also reported.
- Constraint handling = repair, used only for evaluation (Baldwinian): sort, clip to [a+δ, b−δ], forward and backward passes to enforce gaps ≥ δ. δ = 2 × data spacing = 0.01005.
- Rank deficiency: lstsq minimum-norm solution, counted per run.
- Cox–de Boor written by hand (reference + fast triangular form), checked against scipy.interpolate.BSpline (max diff < 1e-12).

## Stage 2: test functions
- The literature benchmarks (Yoshimoto et al. 2003; Gálvez & Iglesias 2011; Gálvez et al. 2015) are closed access, so their formulas could not be checked. All five functions F1–F5 and the tuning function F0 are our own definitions.
- σ_noise = 5 % of the function range, fixed data seeds 100–105, N = 200 equispaced points on [0, 1].

## Stage 3: algorithms
- ANS: verified from arXiv:1401.3376v3 (Algorithm 1, Eq. 1–3, m = c = 20, σ = 0.5). Not specified in the paper: the across degree n for small D (chosen by the common tuning) and bound handling (clipping, as for all algorithms).
- MA: verified from the paper PDF (Eq. 6–22; Sec. 4.1; Appendix A Table A1, 3rd row). Details the paper leaves open were taken from the authors' MATLAB code (github.com/KZervoudakis/Mayfly-Optimization-Algorithm-in-Matlab, MA.m; copy in refs_pdf/authors_code_MA/). Where the code contradicts the paper, the paper is followed (list D1–D5 in src/algorithms/ma.py).
- MA reproduction check (results/ma_reproduction.csv): Sphere, D = 50, [−10, 10], 95,000 NFE, 5 runs. Paper-faithful version: mean 8.7e−6, median 9.4e−9; paper Table 9 reports mean 1.18e−7. The first version (without the code's mutation structure and dance rule) reached only ~2e−2.
- Common tuning procedure (same for all): 3 candidate settings per algorithm, 10 runs each on F0 (not used in the comparison), 20,000 NFE, lowest median SSE wins. Selected: MA σ = 0.01·range; ANS n = D; PSO c1 = c2 = 2, w 0.9→0.4, Vmax = range; DE F = 0.5, CR = 0.1.
- Baselines: PSO with inertia weight (concept: Shi & Eberhart 1998; linear 0.9 -> 0.4 schedule is our choice), DE/rand/1/bin with generational replacement. Population 40 for PSO/DE (= 20 + 20 of MA); ANS m = 20 as in the paper.

## Stage 4: experiments
- Main study: 5 functions × 4 algorithms × 30 runs, 20,000 NFE, seeds 1000–1029 (same seed numbers for every algorithm). Budget 20,000 NFE as suggested; the convergence curves show whether it is enough.
- Wilcoxon rank-sum (two-sided, scipy.stats.ranksums), α = 0.05, Holm correction over the 6 pairs of each function. Rank-sum, not signed-rank, because runs of different algorithms are independent samples.
- Friedman: (a) on the mean SSE of the 5 functions (5 blocks, low power), (b) over 150 (function, run-index) blocks; (b) treats run indices as blocks although runs are not truly paired — reported as a secondary view only.
- Hit rate: share of runs with SSE ≤ (1 + 1e−6) × best SSE found by any run.
- Run times are wall-clock times per run while 12 runs execute in parallel; they compare algorithms only roughly.
- Structural bias: (i) histograms of final knot positions on F1–F5; (ii) Kononova-type test with f(x) ~ U(0,1), D = 6, 20,000 NFE (run count: see Stage 5): final best positions (KS test vs uniform) and histogram of all sampled coordinates. Part of the boundary mass comes from our bound handling (clipping), which is the same for all algorithms.
- BIC extra experiment: K = 2…14, 5 runs per (function, K, algorithm) (fewer than the main study, for cost), best SSE over runs used for BIC/AIC.

## Stage 5: figures and tables (and the Piotrowski 2018 check)
- Piotrowski (2018) read in full (refs_pdf/1-s2.0-S0020025516310398-main.pdf, Inf. Sci. 435, 334–381). Verified points: (i) ANS is described there as a simplified mix of two PSO variants (CLPSO, CGPSO); (ii) structural bias of ANS shown with the Kononova et al. (2015) procedure: f(x) ~ U(0,1), D = 30, 1000 runs, 300,000 NFE, one KS test per coordinate, number of rejected H0 at α = 0.05 (Table 2: 18–30 of 30, weaker for n = 1); (iii) the choice of n is critical and unresolved in the ANS paper; (iv) the "official" ANS MATLAB code differs from the paper: random re-sampling of out-of-bound particles and a restart rule. Our ANS follows the paper's Algorithm 1 (no restart) with clipping, like all algorithms.
- Bias test changed to follow that procedure more closely: 1000 runs per algorithm (was 50) and per-coordinate KS tests with the count of rejections added (pooled KS kept). Same change for all four algorithms. D = 6 and 20,000 NFE kept (our problem size and budget).
- Convergence figure: median with inter-quartile band (a mean ± std band leaves the log axis when the spread exceeds the mean). Values below 1e−7 drawn at 1e−7.
- Tables: experiments/make_tables.py writes paper/tables/*.tex from results/ only. Bold = lowest median (and lowest mean) per function; SSE values with 6 significant digits so that near-ties stay visible.

## Extra experiments (22.12.2026, requested by the user)
- Four additions: error to the true function, effect sizes (Vargha-Delaney A), noise study (2/5/10 %, 10 new realisations each), larger budgets on F4 (20k-200k NFE, 100 runs).
- Design fixed before looking at the results. Parameters are those of the main study; no new tuning for any method.
- GPU port (src/gpu): one thread = one run, float64, same rules as the CPU code; normal equations with banded Cholesky instead of lstsq (max relative SSE difference 2e-15 on 15,000 random, clustered and boundary knot vectors). Final SSE values are recomputed with lstsq. Port checked against the CPU runs (20 rank-sum tests, none significant after Holm).
- **Correction in analyze.py.** Final SSE values of identical solutions differ by about 1e-16, and the old code ranked these differences. Values are now rounded to 9 significant digits and the tie-corrected rank-sum test is used (mannwhitneyu instead of ranksums). Three of 30 comparisons changed: F1 ANS-PSO (= to -), F2 ANS-PSO (+ to =), F3 MA-ANS (- to =). ANS: 8/7/0 to 6/8/1; MA: 3/2/10 to 3/3/9. Friedman ranks changed as well.
- The true error is compared after rounding to 4 significant digits, because it varies by about 1e-7 (relative) between runs that end at the same solution.
- Noise study repeated with K chosen by BIC per data set (requested by the user). Design fixed beforehand: K = 2..14, 5 scan runs per method and K, BIC from the lowest SSE of all methods, one common K for all methods, 30 fresh runs with new seeds.

## Correction to the noise study statistics (22.12.2026, Turkish short version)
- The 10 noise samples per function are scaled to the three levels, so the 150 data sets are 50 independent groups, not 150. experiments/analyze_grouped.py repeats the pooled tests on the 50 groups (mean log median over the levels; sensitivity check on mean ranks). paper/main_tr.tex uses these tests. The tests per noise level are unaffected.
- paper/main.tex and paper/long_version/main.tex still report the pooled tests on 150 data sets.
