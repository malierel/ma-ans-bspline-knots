"""Shared infrastructure: budgeted evaluator, bound handling, result record.

Every algorithm exposes   optimize(f, bounds, max_nfe, seed, **params) -> OptResult
  f       : callable R^D -> R (minimised)
  bounds  : array (D, 2) with [lower, upper] per dimension
  max_nfe : number of objective evaluations allowed (hard limit)
  seed    : integer seed of numpy.random.default_rng

The Evaluator counts every call of f. When the budget is used up it raises
BudgetExhausted *before* evaluating, so no algorithm can exceed max_nfe, and an
algorithm may stop in the middle of a generation.

Bound handling is the same for every algorithm: positions are clipped to the box
(np.clip). This is our choice; neither the MA nor the ANS paper specifies a
bound-handling rule for positions (MA limits only velocities, Eq. 15-16).
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np


class BudgetExhausted(Exception):
    pass


@dataclass
class OptResult:
    best_x: np.ndarray
    best_f: float
    nfe: int
    trace_nfe: np.ndarray      # checkpoints (NFE)
    trace_best: np.ndarray     # best-so-far value at each checkpoint
    info: dict = field(default_factory=dict)


class Evaluator:
    """Counts evaluations, tracks the best-so-far, records a convergence trace."""

    def __init__(self, f, max_nfe: int, trace_every: int = 50):
        self.f = f
        self.max_nfe = int(max_nfe)
        self.nfe = 0
        self.best_f = np.inf
        self.best_x = None
        self.trace_every = int(trace_every)
        self._trace_nfe = []
        self._trace_best = []

    @property
    def remaining(self) -> int:
        return self.max_nfe - self.nfe

    def __call__(self, x) -> float:
        if self.nfe >= self.max_nfe:
            raise BudgetExhausted
        v = float(self.f(x))
        self.nfe += 1
        if v < self.best_f:
            self.best_f = v
            self.best_x = np.array(x, dtype=float, copy=True)
        if self.nfe % self.trace_every == 0 or self.nfe == 1 or self.nfe == self.max_nfe:
            self._trace_nfe.append(self.nfe)
            self._trace_best.append(self.best_f)
        return v

    def result(self, **info) -> OptResult:
        if not self._trace_nfe or self._trace_nfe[-1] != self.nfe:
            self._trace_nfe.append(self.nfe)
            self._trace_best.append(self.best_f)
        return OptResult(best_x=self.best_x, best_f=self.best_f, nfe=self.nfe,
                         trace_nfe=np.asarray(self._trace_nfe),
                         trace_best=np.asarray(self._trace_best), info=info)


def as_bounds(bounds):
    b = np.asarray(bounds, dtype=float)
    if b.ndim != 2 or b.shape[1] != 2:
        raise ValueError("bounds must have shape (D, 2)")
    return b[:, 0].copy(), b[:, 1].copy()


def clip(x, lo, hi):
    return np.minimum(np.maximum(x, lo), hi)
