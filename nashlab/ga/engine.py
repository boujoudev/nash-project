"""
Base algorithm: a genetic algorithm with PARENT-OFFSPRING REPLACEMENT (deterministic crowding).

Each generation (lambda = N children, N = population size):
  1. every individual is the first parent ("target") of exactly one child;
  2. the second parent (mate) is chosen by tournament selection;
  3. the operator that creates each child is drawn from the allocation rule:
         counts ~ Multinomial(lambda, p),  p = selector.probabilities()
  4. children are repaired if needed and evaluated (one evaluation each);
  5. a child replaces its target if it is at least as good;
  6. reward of a child = normalised improvement over its target:
         r = clip( (f_target - f_child) / (f_max - f_min + eps) , 0, 1 )      (minimisation)
     payoff of operator k = mean reward of its children -> selector.update().

The operator allocation is a plug-in (a zero-sum game component or a reference rule). Everything is vectorised with
NumPy; the budget is counted in fitness evaluations.  `generation_step` is shared by the single-population GA
(`run_ga`) and by the island duel (`zsmeta.islands.run_duel`).
"""
from __future__ import annotations
import time
from dataclasses import dataclass, field
import numpy as np


@dataclass
class RunResult:
    best_fitness: float
    evals: int
    runtime: float
    best_hist: np.ndarray                      # best-so-far fitness after each generation (incl. generation 0)
    evals_hist: np.ndarray                     # evaluations used after each generation
    p_hist: np.ndarray = field(default=None)   # (G, K) operator (or island) probabilities used at each generation
    g_hist: np.ndarray = field(default=None)   # (G, K) payoffs observed (nan if unused)
    gap_hist: np.ndarray = field(default=None) # (G,) diagnostic of the game (value / regret / gap)
    ent_hist: np.ndarray = field(default=None) # (G,) entropy of the played mixture
    best_solution: np.ndarray = field(default=None)
    time_hist: np.ndarray = field(default=None) # wall-clock seconds after each generation (incl. generation 0)


def _tournament(fit, m, k, rng):
    idx = rng.integers(0, len(fit), (m, k))
    return idx[np.arange(m), np.argmin(fit[idx], axis=1)]


def generation_step(problem, pop, fit, p, lam, rng, tournament=3):
    """One generation on (pop, fit) with `lam` children and operator probabilities p. Updates pop/fit in place.
    Returns (payoffs g (nan if unused), counts)."""
    N, K = len(pop), len(problem.operators)
    counts = rng.multinomial(lam, p / p.sum())
    targets = rng.permutation(N)[:lam]
    mates = _tournament(fit, lam, tournament, rng)
    children = np.empty((lam,) + pop.shape[1:], dtype=pop.dtype)
    op_id = np.repeat(np.arange(K), counts)
    pos = 0
    for k in range(K):
        c = counts[k]
        if c:
            sl = slice(pos, pos + c)
            children[sl] = problem.operators[k].fn(problem, pop, fit, targets[sl], mates[sl], rng)
            pos += c
    children = problem.repair(children)
    cfit = problem.evaluate(children)
    spread = max(fit.max() - fit.min(), 1e-12 * max(1.0, abs(fit.min())))
    r = np.clip((fit[targets] - cfit) / spread, 0.0, 1.0)
    tot = np.bincount(op_id, weights=r, minlength=K)
    g = np.where(counts > 0, tot / np.maximum(counts, 1), np.nan)
    better = cfit <= fit[targets]
    pop[targets[better]] = children[better]
    fit[targets[better]] = cfit[better]
    return g, counts


def run_ga(problem, selector, seed=0, init_seed=None, pop_size=None, budget=None,
           tournament=3, record=True, stop_error=None, max_time=None) -> RunResult:
    N = pop_size or problem.pop_size
    budget = budget or problem.budget
    rng = np.random.default_rng(seed)
    rng_init = np.random.default_rng(seed if init_seed is None else init_seed)   # paired initial populations
    t0 = time.perf_counter()
    pop = problem.repair(problem.init_population(N, rng_init))   # initial individuals must be feasible too
    fit = problem.evaluate(pop)
    evals = N
    best_hist, evals_hist, time_hist = [fit.min()], [evals], [time.perf_counter() - t0]
    p_hist, g_hist, gap_hist, ent_hist = [], [], [], []

    while evals < budget:
        lam = min(N, budget - evals)
        p = selector.probabilities()
        g, counts = generation_step(problem, pop, fit, p, lam, rng, tournament)
        evals += lam
        if record:
            p_hist.append(p.copy()); g_hist.append(g)
            gap_hist.append(getattr(selector, "gap", 0.0)); ent_hist.append(selector.entropy())
        selector.update(np.nan_to_num(g), counts)
        best_hist.append(min(best_hist[-1], fit.min()))
        evals_hist.append(evals); time_hist.append(time.perf_counter() - t0)
        if stop_error is not None and problem.error(best_hist[-1]) <= stop_error:
            break
        if max_time is not None and time_hist[-1] > max_time:
            break

    i = int(np.argmin(fit))
    return RunResult(
        best_fitness=float(fit[i]), evals=evals, runtime=time.perf_counter() - t0,
        best_hist=np.asarray(best_hist), evals_hist=np.asarray(evals_hist),
        p_hist=np.asarray(p_hist) if record else None, g_hist=np.asarray(g_hist) if record else None,
        gap_hist=np.asarray(gap_hist) if record else None, ent_hist=np.asarray(ent_hist) if record else None,
        best_solution=pop[i].copy(), time_hist=np.asarray(time_hist))
