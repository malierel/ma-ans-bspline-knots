"""Standard global-best PSO with linearly decreasing inertia weight.

Kennedy & Eberhart (1995) with the inertia weight of Shi & Eberhart (1998,
"A modified particle swarm optimizer"). The linear schedule 0.9 -> 0.4 is our
choice and is not attributed to that paper.
  v <- w v + c1 r1 (pbest - x) + c2 r2 (gbest - x),  r1, r2 ~ U(0,1) per component
  x <- x + v
Velocity clamp |v_d| <= vmax_frac * (upper_d - lower_d); positions clipped to the box.
w is decreased with the consumed budget, w = w_max - (w_max - w_min) * nfe / max_nfe,
so the schedule is defined for a fixed NFE budget.

Defaults: swarm size 40 (same total population as MA), c1 = c2 = 2.0,
w: 0.9 -> 0.4, vmax_frac = 0.2 (our choice; the same Vmax rule style as MA but a
value commonly used with PSO).
"""
from __future__ import annotations

import numpy as np

from .common import BudgetExhausted, Evaluator, as_bounds, clip

DEFAULTS = dict(n_pop=40, c1=2.0, c2=2.0, w_max=0.9, w_min=0.4, vmax_frac=0.2)


def optimize(f, bounds, max_nfe, seed, trace_every=50, **params):
    p = {**DEFAULTS, **params}
    rng = np.random.default_rng(seed)
    lo, hi = as_bounds(bounds)
    D = lo.size
    N = int(p["n_pop"])
    vmax = p["vmax_frac"] * (hi - lo)
    ev = Evaluator(f, max_nfe, trace_every)
    try:
        x = lo + rng.random((N, D)) * (hi - lo)
        v = rng.uniform(-vmax, vmax, (N, D))
        fx = np.array([ev(xi) for xi in x])
        pb, fpb = x.copy(), fx.copy()
        ib = np.argmin(fpb); gb, fgb = pb[ib].copy(), fpb[ib]
        while True:
            w = p["w_max"] - (p["w_max"] - p["w_min"]) * ev.nfe / ev.max_nfe
            r1 = rng.random((N, D)); r2 = rng.random((N, D))
            v = w * v + p["c1"] * r1 * (pb - x) + p["c2"] * r2 * (gb - x)
            v = clip(v, -vmax, vmax)
            x = clip(x + v, lo, hi)
            for i in range(N):
                fx[i] = ev(x[i])
                if fx[i] < fpb[i]:
                    fpb[i] = fx[i]; pb[i] = x[i].copy()
                    if fx[i] < fgb:
                        fgb = fx[i]; gb = x[i].copy()
    except BudgetExhausted:
        pass
    return ev.result(algorithm="PSO", params=p)
