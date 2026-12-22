"""Check how well our MA reproduces the paper's Sphere result and which
paper/code disagreement (D1-D5 in src/algorithms/ma.py) explains the gap.

Paper, Table 9: Sphere, D = 50, [-10, 10], 95,000 NFE, MA average 1.1777E-07,
best 6.5351E-13 (50 replications). Here: 5 runs per variant.
Writes results/ma_reproduction.csv.
"""
import os
import sys

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.algorithms import ma  # noqa: E402

RES = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "results")


def sphere(x):
    return float(np.sum(x ** 2))


def rastrigin(x):
    return float(10 * x.size + np.sum(x ** 2 - 10 * np.cos(2 * np.pi * x)))


C = ma.CODE_VARIANT
VARIANTS = {
    "paper (default)": {},
    "D1 componentwise distance": {"distance": C["distance"]},
    "D2 dance with g": {"dance_gravity": True},
    "D3 code d, fl, damping": {k: C[k] for k in ("d", "fl", "delta_d", "delta_fl")},
    "D4 code mut_rate 0.01": {"mut_rate": C["mut_rate"]},
    "D5 ordered split": {"split": C["split"]},
    "authors' code (D1-D5)": dict(C),
}


def run(fname, f, name, kw, seed):
    b = np.array([[-10.0, 10.0]] * 50) if fname == "Sphere" else np.array([[-5.12, 5.12]] * 50)
    r = ma.optimize(f, b, 95000, seed, trace_every=1000, **kw)
    return dict(function=fname, variant=name, seed=seed, best_f=r.best_f)


def main():
    jobs = [(fn, f, n, kw, s) for fn, f in (("Sphere", sphere), ("Rastrigin", rastrigin))
            for n, kw in VARIANTS.items() for s in range(5)]
    rows = Parallel(n_jobs=-1)(delayed(run)(*j) for j in jobs)
    df = pd.DataFrame(rows)
    os.makedirs(RES, exist_ok=True)
    df.to_csv(os.path.join(RES, "ma_reproduction.csv"), index=False)
    s = df.groupby(["function", "variant"], sort=False)["best_f"].agg(["mean", "min", "median"])
    print("Paper Table 9 (Sphere 50D, 95k NFE): MA mean 1.1777E-07, best 6.5351E-13")
    print(s.to_string(float_format=lambda v: f"{v:.3e}"))


if __name__ == "__main__":
    main()
