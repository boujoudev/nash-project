"""
ZS4 - DUEL OF POPULATIONS: a zero-sum game between islands.

M islands (sub-populations) each play a FIXED operator mixture (here: the 'Classic' mixture and the 'Uniform'
mixture, the two static references). Every epoch (E generations) the islands play a zero-sum game for the evaluation
budget of the next epoch:
    payoff of island i  =  its relative progress  r_i = (drop of its best fitness during the epoch, normalised by the
                           largest drop)  minus the average of all islands      (payoffs sum to zero)
The budget shares a_i are updated with fixed-share Hedge (no-regret play of the zero-sum game, so the shares track the
island that currently makes progress while no island is ever starved), and the global best individual is copied into
the other islands (it replaces their worst individual) so that islands help each other.

The payoff is an OUTCOME signal (progress of the best solution), unlike the myopic per-child reward of ZS1-ZS3.
"""
from __future__ import annotations
import time
import numpy as np
from .engine import RunResult, generation_step


def run_duel(problem, mixes, seed=0, init_seed=None, pop_size=None, budget=None, tournament=3, epoch=10,
             eta=1.0, alpha=0.05, a_min=0.15, migrate=True, record=True, stop_error=None, max_time=None) -> RunResult:
    N = pop_size or problem.pop_size
    budget = budget or problem.budget
    mixes = [np.asarray(m, float) / np.sum(m) for m in mixes]
    M = len(mixes)
    rng = np.random.default_rng(seed)
    rng_init = np.random.default_rng(seed if init_seed is None else init_seed)
    t0 = time.perf_counter()
    pops = [problem.repair(problem.init_population(N, rng_init)) for _ in range(M)]
    fits = [problem.evaluate(p) for p in pops]
    evals = M * N
    best = lambda: min(f.min() for f in fits)
    best_hist, evals_hist, time_hist = [best()], [evals], [time.perf_counter() - t0]
    w = np.full(M, 1.0 / M)
    a = np.full(M, 1.0 / M)
    start_best = np.array([f.min() for f in fits]); gens = 0; t = 0
    p_hist, gap_hist, ent_hist = [], [], []

    while evals < budget:
        lam = min(N, budget - evals)
        lam_i = np.floor(a * lam).astype(int)
        lam_i[np.argmax(a)] += lam - lam_i.sum()
        for i in range(M):
            if lam_i[i] > 0:
                generation_step(problem, pops[i], fits[i], mixes[i], int(lam_i[i]), rng, tournament)
        evals += lam
        gens += 1
        best_hist.append(min(best_hist[-1], best())); evals_hist.append(evals); time_hist.append(time.perf_counter() - t0)
        if record:
            p_hist.append(a.copy()); ent_hist.append(float(-(a * np.log(a + 1e-300)).sum())); gap_hist.append(0.0)
        if gens % epoch == 0:                                              # end of an epoch: play the zero-sum game
            now = np.array([f.min() for f in fits])
            drop = np.maximum(start_best - now, 0.0)
            r = drop / drop.max() if drop.max() > 0 else np.zeros(M)
            u = r - r.mean()                                              # zero-sum payoffs
            t += 1
            eta_t = eta * np.sqrt(8.0 * np.log(max(M, 2)) / t)
            w = w * np.exp(eta_t * (u - u.max())); w /= w.sum()
            w = (1 - alpha) * w + alpha / M                               # fixed share
            a = a_min + (1 - M * a_min) * w
            if migrate:
                g_i = int(np.argmin(now))
                champ = pops[g_i][int(np.argmin(fits[g_i]))].copy(); champ_f = fits[g_i].min()
                for i in range(M):
                    if i != g_i and champ_f < fits[i].min():
                        worst = int(np.argmax(fits[i])); pops[i][worst] = champ; fits[i][worst] = champ_f
            start_best = np.array([f.min() for f in fits])
        if stop_error is not None and problem.error(best_hist[-1]) <= stop_error:
            break
        if max_time is not None and time_hist[-1] > max_time:
            break

    gi = int(np.argmin([f.min() for f in fits]))
    sol = pops[gi][int(np.argmin(fits[gi]))].copy()
    return RunResult(best_fitness=float(best()), evals=evals, runtime=time.perf_counter() - t0,
                     best_hist=np.asarray(best_hist), evals_hist=np.asarray(evals_hist),
                     p_hist=np.asarray(p_hist) if record else None, g_hist=None,
                     gap_hist=np.asarray(gap_hist) if record else None, ent_hist=np.asarray(ent_hist) if record else None,
                     best_solution=sol, time_hist=np.asarray(time_hist))
