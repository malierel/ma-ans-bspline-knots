"""Compile main.tex (English), main_tr.tex (Turkish) and long_version/main.tex, all with
paper/ as working folder (pdflatex, bibtex, pdflatex x2).

Skipped with a message if pdflatex or bibtex is not installed, so the numerical
part of run_all.py also works on machines without LaTeX.
"""
import os
import shutil
import subprocess
import sys

PAPER = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "paper")


def main():
    if not (shutil.which("pdflatex") and shutil.which("bibtex")):
        print("pdflatex/bibtex not found: paper not compiled")
        return 0
    seq = []
    for job, src in [("main", "main.tex"), ("main_tr", "main_tr.tex"), ("main_long", "long_version/main.tex")]:
        tex = ["pdflatex", "-interaction=nonstopmode", "-halt-on-error", "-jobname=" + job, src]
        seq += [tex, ["bibtex", job], tex, tex]
    with open(os.path.join(PAPER, "build.log"), "w", encoding="utf-8", errors="replace") as log:
        for cmd in seq:
            r = subprocess.run(cmd, cwd=PAPER, stdout=log, stderr=subprocess.STDOUT)
            if r.returncode != 0:
                print(f"{' '.join(cmd)} failed; see paper/build.log")
                return 1
    os.replace(os.path.join(PAPER, "main_long.pdf"), os.path.join(PAPER, "long_version", "main.pdf"))
    print("paper/main.pdf, main_tr.pdf and long_version/main.pdf written")
    return 0


if __name__ == "__main__":
    sys.exit(main())
