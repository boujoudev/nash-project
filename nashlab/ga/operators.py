"""Real-coded variation operators of the GA (reused from the previous project): fn(problem, pop, fit, targets, mates, rng) -> children."""
import numpy as np


def blx(P, pop, fit, a, b, rng, alpha=0.5):
    x, y = pop[a], pop[b]
    lo, hi = np.minimum(x, y), np.maximum(x, y)
    d = hi - lo
    return rng.uniform(lo - alpha * d, hi + alpha * d)


def sbx(P, pop, fit, a, b, rng, eta=15.0):
    x, y = pop[a], pop[b]
    u = rng.random(x.shape)
    beta = np.where(u <= 0.5, (2 * u) ** (1 / (eta + 1)), (1 / (2 * (1 - u) + 1e-300)) ** (1 / (eta + 1)))
    c1 = 0.5 * ((1 + beta) * x + (1 - beta) * y)
    c2 = 0.5 * ((1 - beta) * x + (1 + beta) * y)
    return np.where(rng.random((len(a), 1)) < 0.5, c1, c2)


def _binomial(target, mutant, rng, cr=0.9):
    m, d = target.shape
    mask = rng.random((m, d)) < cr
    mask[np.arange(m), rng.integers(0, d, m)] = True
    return np.where(mask, mutant, target)


def de_rand1(P, pop, fit, a, b, rng, F=0.5):
    r = rng.integers(0, len(pop), (len(a), 3))
    return _binomial(pop[a], pop[r[:, 0]] + F * (pop[r[:, 1]] - pop[r[:, 2]]), rng)


def de_ctb1(P, pop, fit, a, b, rng, F=0.5):
    r = rng.integers(0, len(pop), (len(a), 2))
    best = pop[int(np.argmin(fit))]
    x = pop[a]
    return _binomial(x, x + F * (best - x) + F * (pop[r[:, 0]] - pop[r[:, 1]]), rng)


def gauss(sigma_frac, pm):
    def op(P, pop, fit, a, b, rng):
        x = pop[a]
        mask = rng.random(x.shape) < pm
        return x + mask * rng.normal(0.0, sigma_frac * getattr(P, 'span', P.hi - P.lo), x.shape)
    return op
