"""Reproduce every result, table and figure with one command:

    python experiments/run_all.py            # everything
    python experiments/run_all.py --skip-bic # without the (slow) BIC extra experiment
    python experiments/run_all.py --from analyze   # start at a given step

Steps (in order); each step reads only files written by earlier steps:
  tests           unit tests (B-spline vs scipy, problem, algorithms)
  describe        test-case table, data, landscape probe, preview figure
  ma_repro        MA reproduction check against the paper (Sphere 50D)
  tune            common tuning procedure on F0
  main            30 runs x 5 functions x 4 algorithms
  analyze         statistics (summary, Wilcoxon, Friedman, F5 knot error, ...)
  bias            structural-bias test on a random objective
  bic             extra experiment: K selection with BIC
  gpu             noise levels, larger budgets, check of the GPU port (needs an NVIDIA GPU
                  and CuPy; otherwise the stored result files are used)
  extra           true error, effect sizes, statistics of the GPU experiments
  grouped         pooled noise tests on the 50 independent noise samples
  figures         all figures (PDF + PNG)
  tables          LaTeX tables (paper/tables/)
  turkish         Turkish tables and figures; same numbers in both versions
  check           numbers in the paper text vs results/
  paper           compile the three papers (skipped if LaTeX is missing)
"""
from __future__ import annotations

import argparse
import os
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)

STEPS = [
    ("tests", [sys.executable, "-m", "unittest", "discover", "-s", "tests"]),
    ("describe", [sys.executable, os.path.join(HERE, "describe_testcases.py")]),
    ("ma_repro", [sys.executable, os.path.join(HERE, "ma_reproduction.py")]),
    ("tune", [sys.executable, os.path.join(HERE, "tune.py")]),
    ("main", [sys.executable, os.path.join(HERE, "run_main.py")]),
    ("analyze", [sys.executable, os.path.join(HERE, "analyze.py")]),
    ("bias", [sys.executable, os.path.join(HERE, "structural_bias.py")]),
    ("bic", [sys.executable, os.path.join(HERE, "bic.py")]),
    ("gpu", [sys.executable, os.path.join(HERE, "gpu_experiments.py")]),
    ("extra", [sys.executable, os.path.join(HERE, "analyze_extra.py")]),
    ("grouped", [sys.executable, os.path.join(HERE, "analyze_grouped.py")]),
    ("figures", [sys.executable, os.path.join(HERE, "make_figures.py")]),
    ("tables", [sys.executable, os.path.join(HERE, "make_tables.py")]),
    ("turkish", [sys.executable, os.path.join(HERE, "make_turkish.py")]),
    ("check", [sys.executable, os.path.join(HERE, "check_paper_numbers.py")]),
    ("paper", [sys.executable, os.path.join(HERE, "build_paper.py")]),
]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--skip-bic", action="store_true")
    ap.add_argument("--from", dest="start", default=None, choices=[s for s, _ in STEPS])
    args = ap.parse_args()
    names = [s for s, _ in STEPS]
    first = names.index(args.start) if args.start else 0
    t_all = time.perf_counter()
    for name, cmd in STEPS[first:]:
        if name == "bic" and args.skip_bic:
            continue
        script = cmd[-1]
        if script.endswith(".py") and not os.path.exists(script):
            print(f"[skip] {name}: {os.path.basename(script)} not present")
            continue
        print(f"\n=== {name} ===", flush=True)
        t0 = time.perf_counter()
        r = subprocess.run(cmd, cwd=ROOT)
        if r.returncode != 0:
            sys.exit(f"step '{name}' failed with exit code {r.returncode}")
        print(f"--- {name} done in {time.perf_counter() - t0:.1f} s", flush=True)
    print(f"\nall steps finished in {time.perf_counter() - t_all:.1f} s")


if __name__ == "__main__":
    main()
