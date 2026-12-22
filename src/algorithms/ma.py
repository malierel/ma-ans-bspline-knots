"""Mayfly Optimization Algorithm (MA), Zervoudakis & Tsafarakis (2020),
Computers & Industrial Engineering 145, 106559, doi:10.1016/j.cie.2020.106559.

Implemented: the "Improved MA" (IMA) of Section 4.1, i.e. basic MA (Sec. 3.2) plus
all improvements of Sec. 3.3: velocity limit (Eq. 15-16), gravity coefficient
(Eq. 17-18), geometric reduction of nuptial dance and random flight (Eq. 20-21),
Gaussian mutation of offspring (Eq. 22).

Sources, in order of precedence
  [P] the paper (equations, parameter values of Sec. 4.1 / Appendix A Table A1);
  [C] the authors' MATLAB code, MA.m from github.com/KZervoudakis/
      Mayfly-Optimization-Algorithm-in-Matlab (copy in refs_pdf/authors_code_MA/),
      used ONLY for details the paper does not specify.
Where [P] and [C] disagree, [P] is the default and [C] is available as an option.

Equations [P], minimisation:
  males   (17)  v_ij <- g v_ij + a1 exp(-beta r_p^2)(pbest_ij - x_ij) + a2 exp(-beta r_g^2)(gbest_j - x_ij)
  dancing (11)  v_ij <- v_ij + d r,  r ~ U[-1, 1]
  females (18)  v_ij <- g v_ij + a2 exp(-beta r_mf^2)(x_ij - y_ij)  if f(y_i) > f(x_i)
                v_ij <- g v_ij + fl r                                 otherwise
  (6),(12) x <- x + v ;  (15)-(16) |v_ij| <= Vmax = 0.1 (xmax - xmin)
  (14) off1 = L male + (1 - L) female, off2 = L female + (1 - L) male, offspring v = 0
  (20)-(21) d_t = d_0 delta^t, fl_t = fl_0 delta^t ;  (22) off' = off + sigma N(0, 1)
Parameter values [P]: 20 males + 20 females, a1 = 1, a2 = 1.5, beta = 2, d0 = 0.1,
fl0 = 0.1, g = 0.8 (fixed), delta = 0.77, Vmax factor 0.1, crossover rate 0.95,
mutation rate 0.1.

Details NOT specified in the paper, taken from the authors' code [C]
  C1  Mating: the i-th best male mates with the i-th best female for the best
      nc/2 pairs; nc = number of offspring. [C] uses nc = 20 for 20 + 20 mayflies;
      we use nc = 2 * round(0.95 * n_pop / 2) (= 20 for n_pop = 20, so the paper's
      crossover rate 0.95 and [C] give the same number).
  C2  L in Eq. (14): one U(0, 1) value per dimension; offspring clipped to the box.
  C3  Mutation: nm = round(0.05 * n_pop) mutants (= 1); each copies a random
      offspring and perturbs ceil(mu * D) randomly chosen variables with Eq. (22).
      [C] names mu the "mutation rate" (mu = 0.01 in [C]); we use the paper's
      mutation rate 0.1 for mu.
  C4  Mutation step sigma = 0.1 * (xmax - xmin) in [C]. On the user's request sigma is
      chosen by the common tuning procedure; 0.1 * range is the first candidate.
  C5  Which males dance (Eq. 11): [C] lets a male dance when its current cost is not
      worse than the global best cost; all others use Eq. (17).
  C6  Initial velocities are zero; mutants also get zero velocity and pbest = own
      position; females keep no personal best and do not update gbest.
  C7  Order within an iteration: females move and are evaluated first (compared with
      the paired male's cost before the males move), then males, then mating.
  C8  The first iteration uses d0 and fl0 (damping applied at the end of each
      iteration), i.e. t starts at 0 in Eq. (20)-(21).

Disagreements between [P] and [C] (default = paper; option = code)
  D1  distance   : [P] Eq. (10) Euclidean distance r = ||x - X||, one scalar factor
                   exp(-beta r^2) per mayfly.  [C] r_j = x_j - X_j per dimension,
                   factor exp(-beta r_j^2) per dimension.   -> option distance=
                   "euclidean" | "componentwise"
  D2  dance eq.  : [P] Eq. (11) v + d r.  [C] g v + d r.     -> option dance_gravity
  D3  d0, fl0, damping: [P] 0.1, 0.1, delta = 0.77.  [C] dance = 5, fl = 1,
                   dance_damp = 0.8, fl_damp = 0.99.        -> parameters d, fl,
                   delta_d, delta_fl
  D4  mutation rate: [P] 0.1.  [C] mu = 0.01.               -> parameter mut_rate
  D5  offspring split: [P] Fig. 1 "separate offspring to male and female randomly".
                   [C] first half (all off1) -> males, rest (off2 + mutants) ->
                   females.                                  -> option split
"""
from __future__ import annotations

import math

import numpy as np

from .common import BudgetExhausted, Evaluator, as_bounds, clip

DEFAULTS = dict(n_pop=20, a1=1.0, a2=1.5, beta=2.0, d=0.1, fl=0.1, g=0.8,
                delta_d=0.77, delta_fl=0.77, vmax_frac=0.1, cross_rate=0.95,
                mut_rate=0.1, mutant_frac=0.05, mut_sigma_frac=0.1,
                distance="euclidean", dance_gravity=False, split="random")

# the authors' MATLAB code settings where they differ from the paper (D1-D5)
CODE_VARIANT = dict(distance="componentwise", dance_gravity=True, d=5.0, fl=1.0,
                    delta_d=0.8, delta_fl=0.99, mut_rate=0.01, split="ordered")


def _attraction(diff, beta, mode):
    """exp(-beta r^2) factor for displacement vectors diff (rows)."""
    if mode == "euclidean":
        return np.exp(-beta * np.sum(diff ** 2, axis=1))[:, None]
    if mode == "componentwise":
        return np.exp(-beta * diff ** 2)
    raise ValueError(mode)


def optimize(f, bounds, max_nfe, seed, trace_every=50, **params):
    p = {**DEFAULTS, **params}
    rng = np.random.default_rng(seed)
    lo, hi = as_bounds(bounds)
    D = lo.size
    span = hi - lo
    N = int(p["n_pop"])
    vmax = p["vmax_frac"] * span                              # Eq. (16)
    sigma = p["mut_sigma_frac"] * span                        # C4
    n_off = 2 * int(round(p["cross_rate"] * N / 2))           # C1
    n_mut = int(round(p["mutant_frac"] * N))                  # C3
    n_mu = int(math.ceil(p["mut_rate"] * D))                  # C3 / D4
    beta, mode = p["beta"], p["distance"]
    ev = Evaluator(f, max_nfe, trace_every)

    try:
        x = lo + rng.random((N, D)) * span                    # males
        vm = np.zeros((N, D))                                 # C6
        fx = np.array([ev(v) for v in x])
        pbest, fp = x.copy(), fx.copy()
        y = lo + rng.random((N, D)) * span                    # females
        vf = np.zeros((N, D))
        fy = np.array([ev(v) for v in y])
        ib = np.argmin(fp); gbest, fg = pbest[ib].copy(), fp[ib]
        d_t, fl_t, g = p["d"], p["fl"], p["g"]                # C8, g fixed

        while True:
            # --- females (Eq. 18), female i paired with male i (rank order), C7
            for i in range(N):
                e = rng.uniform(-1.0, 1.0, D)
                if fy[i] > fx[i]:
                    diff = (x[i] - y[i])[None, :]
                    vf[i] = g * vf[i] + p["a2"] * _attraction(diff, beta, mode)[0] * (x[i] - y[i])
                else:
                    vf[i] = g * vf[i] + fl_t * e
                vf[i] = clip(vf[i], -vmax, vmax)              # Eq. (15)
                y[i] = clip(y[i] + vf[i], lo, hi)             # Eq. (12) + box
                fy[i] = ev(y[i])

            # --- males (Eq. 17 / Eq. 11)
            for i in range(N):
                e = rng.uniform(-1.0, 1.0, D)
                if fx[i] > fg:                                # C5
                    dp = (pbest[i] - x[i])[None, :]
                    dg = (gbest - x[i])[None, :]
                    vm[i] = (g * vm[i]
                             + p["a1"] * _attraction(dp, beta, mode)[0] * (pbest[i] - x[i])
                             + p["a2"] * _attraction(dg, beta, mode)[0] * (gbest - x[i]))
                else:                                         # nuptial dance
                    vm[i] = (g * vm[i] if p["dance_gravity"] else vm[i]) + d_t * e
                vm[i] = clip(vm[i], -vmax, vmax)
                x[i] = clip(x[i] + vm[i], lo, hi)             # Eq. (6) + box
                fx[i] = ev(x[i])
                if fx[i] < fp[i]:                             # Eq. (8)
                    fp[i] = fx[i]; pbest[i] = x[i].copy()
                    if fx[i] < fg:                            # Eq. (9)
                        fg = fx[i]; gbest = x[i].copy()

            # --- rank the mayflies
            o = np.argsort(fx, kind="stable"); x, vm, fx, pbest, fp = x[o], vm[o], fx[o], pbest[o], fp[o]
            o = np.argsort(fy, kind="stable"); y, vf, fy = y[o], vf[o], fy[o]

            # --- mating (Eq. 14), C1-C2
            k2 = n_off // 2
            L = rng.random((k2, D))
            off1 = clip(L * x[:k2] + (1.0 - L) * y[:k2], lo, hi)
            off2 = clip(L * y[:k2] + (1.0 - L) * x[:k2], lo, hi)
            offs = np.vstack([off1, off2])                    # order as in [C]
            f_off = np.empty(offs.shape[0])
            for k in range(offs.shape[0]):
                f_off[k] = ev(offs[k])
                if f_off[k] < fg:
                    fg = f_off[k]; gbest = offs[k].copy()

            # --- mutation (Eq. 22), C3-C4
            if n_mut > 0 and offs.shape[0] > 0:
                mut = offs[rng.integers(0, offs.shape[0], n_mut)].copy()
                for k in range(n_mut):
                    j = rng.choice(D, size=n_mu, replace=False)
                    mut[k, j] = mut[k, j] + sigma[j] * rng.standard_normal(n_mu)
                mut = clip(mut, lo, hi)
                f_mut = np.empty(n_mut)
                for k in range(n_mut):
                    f_mut[k] = ev(mut[k])
                    if f_mut[k] < fg:
                        fg = f_mut[k]; gbest = mut[k].copy()
                offs = np.vstack([offs, mut]); f_off = np.concatenate([f_off, f_mut])

            # --- split offspring into males / females and keep the best (D5)
            n_new = offs.shape[0]
            order = rng.permutation(n_new) if p["split"] == "random" else np.arange(n_new)
            half = int(math.floor(n_new / 2 + 0.5))           # MATLAB round()
            om, of = order[:half], order[half:]
            X = np.vstack([x, offs[om]]); FX = np.concatenate([fx, f_off[om]])
            VM = np.vstack([vm, np.zeros((om.size, D))])
            PB = np.vstack([pbest, offs[om]]); FP = np.concatenate([fp, f_off[om]])
            o = np.argsort(FX, kind="stable")[:N]
            x, fx, vm, pbest, fp = X[o], FX[o], VM[o], PB[o], FP[o]
            Y = np.vstack([y, offs[of]]); FY = np.concatenate([fy, f_off[of]])
            VF = np.vstack([vf, np.zeros((of.size, D))])
            o = np.argsort(FY, kind="stable")[:N]
            y, fy, vf = Y[o], FY[o], VF[o]

            # --- damping of dance and flight (Eq. 20-21), C8
            d_t *= p["delta_d"]
            fl_t *= p["delta_fl"]
    except BudgetExhausted:
        pass
    return ev.result(algorithm="MA", params=p)
