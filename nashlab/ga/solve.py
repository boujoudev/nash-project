"""High-level entry point of Part I:  solve_nash_ga(A, B, objective=..., algo=...)."""
from __future__ import annotations
import time
import numpy as np
from .nash_problem import NashProblem
from .engine import run_ga
from .islands import run_duel
from ..games import exploitability
from ..solvers import refine_by_support


class _Fixed:                                   # static operator mixture (the 'Classic' GA)
    def __init__(self, p): self.p = np.asarray(p, float) / np.sum(p); self.gap = 0.0
    def probabilities(self): return self.p
    def update(self, g, counts): pass
    def entropy(self): return float(-(self.p * np.log(self.p + 1e-300)).sum())


def solve_nash_ga(A, B, objective="indiff", algo="classic", seed=0, eps=1e-3, max_time=5.0, budget=5_000_000,
                  refine=False, pop_size=100, duel_params=None):
    """Run the GA until the exploitability (of payoffs rescaled to [0,1]) is below eps, the time limit or the budget is hit.
    algo = 'classic' (one population, 80% BLX / 20% small Gaussian mutation) or 'duel' (two islands Classic vs Uniform, zero-sum
    budget game with Hedge).  Returns a dict with x, y, exploitability, evaluations, time and the improvement history."""
    prob = NashProblem(A, B, objective=objective, budget=budget)
    K = len(prob.operators)
    classic = np.zeros(K)
    for k, w in prob.classic_mix.items():
        classic[k] = w
    t0 = time.perf_counter()
    if algo == "classic":
        run_ga(prob, _Fixed(classic), seed=seed, pop_size=pop_size, budget=budget, stop_error=eps, max_time=max_time, record=False)
    elif algo == "duel":
        kw = dict(epoch=10, eta=1.0, alpha=0.05, a_min=0.15); kw.update(duel_params or {})
        run_duel(prob, [classic, np.ones(K)], seed=seed, pop_size=pop_size, budget=budget, stop_error=eps, max_time=max_time,
                 record=False, **kw)
    else:
        raise ValueError(algo)
    x, y = prob.best_xy
    t_ga = time.perf_counter() - t0
    out = dict(x=x, y=y, expl=prob.best_expl, evals=prob.n_evals, time=t_ga, history=prob.history, refined=False)
    if refine:
        t1 = time.perf_counter()
        xr, yr, ok = refine_by_support(prob.A, prob.B, x, y)
        out.update(x=xr, y=yr, expl=exploitability(prob.A, prob.B, xr, yr), refined=ok, time=t_ga + time.perf_counter() - t1)
    return out


def time_to_eps(history, eps):
    """First time at which the best exploitability seen was <= eps (nan if never)."""
    for t, _, e in history:
        if e <= eps:
            return t
    return float("nan")
