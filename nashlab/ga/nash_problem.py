"""Part I - mixed Nash equilibrium of a bimatrix game as an optimisation problem solved by a genetic algorithm.

Unknowns : the two probability vectors (x, y), encoded as logits + softmax so that they are always on the simplex.
System   : for a Nash equilibrium with supports (Sx, Sy), with u = A y (row payoffs) and w = B^T x (column payoffs)
              u_i = v for all i in Sx          (indifference on the support)
              u_i <= v for all i not in Sx     (no profitable deviation outside the support)       and same for w.
Objectives (both are 0 <=> Nash equilibrium; payoffs are first rescaled to [0, 1], which does not change the equilibria):
  'exploit' : E(x, y) = sum_i x_i (max u - u_i) + sum_j y_j (max w - w_j)            (sum of the two regrets, = exploitability)
  'indiff'  : sum_i x_i (u_i - v)^2  +  sum_i max(0, u_i - v)^2   (+ same for the column player), with v = x.u
              first term  = variance of the payoff inside the support (indifference), second = deviations outside it.
The reported quality of any candidate is ALWAYS the exploitability, whatever objective drives the search.
"""
from __future__ import annotations
import time
import numpy as np
from .base import Problem, Operator
from .operators import blx, sbx, de_rand1, de_ctb1, gauss


def _softmax_rows(z):
    z = z - z.max(axis=1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=1, keepdims=True)


class NashProblem(Problem):
    family = "nash"
    pop_size = 100

    def __init__(self, A, B, objective="indiff", budget=1_000_000, with_br=True):
        A = np.asarray(A, float); B = np.asarray(B, float)
        lo = [A.min(), B.min()]; hi = [A.max(), B.max()]
        self.A = (A - lo[0]) / (hi[0] - lo[0]) if hi[0] > lo[0] else np.zeros_like(A)      # scale-free: payoffs in [0, 1]
        self.B = (B - lo[1]) / (hi[1] - lo[1]) if hi[1] > lo[1] else np.zeros_like(B)
        self.m, self.n = A.shape
        self.objective = objective
        self.dim, self.name, self.budget = self.m + self.n, f"nash-{self.m}x{self.n}-{objective}", budget
        self.lo, self.hi, self.span = -20.0, 20.0, 6.0
        ops = [Operator("BLX-0.5", "crossover", blx), Operator("SBX", "crossover", sbx),
               Operator("DE/rand/1", "de", de_rand1), Operator("DE/current-to-best/1", "de", de_ctb1),
               Operator("Gauss-large", "mutation", gauss(0.10, 0.10)), Operator("Gauss-small", "mutation", gauss(0.005, 0.10))]
        if with_br:
            ops.append(Operator("Best-response step", "mutation", _br_step))
        self.operators = ops
        self.classic_mix = {0: 0.8, 5: 0.2}
        self.reset_tracking()

    # --- tracking of the best exploitability seen (anytime quality measure, independent of the objective) ----------------
    def reset_tracking(self):
        self.best_expl = np.inf; self.best_xy = None; self.history = []; self.n_evals = 0; self._t0 = time.perf_counter()

    def decode(self, pop):
        return _softmax_rows(pop[:, :self.m]), _softmax_rows(pop[:, self.m:])

    def init_population(self, n, rng):
        return rng.uniform(-3.0, 3.0, (n, self.dim))

    def repair(self, children):
        return np.clip(children, self.lo, self.hi)

    def action_values(self, p, q):
        return q @ self.A.T, p @ self.B                       # (pop, m) row payoffs u and (pop, n) column payoffs w

    def evaluate(self, pop):
        p, q = self.decode(pop)
        u, w = self.action_values(p, q)
        vu = (p * u).sum(1, keepdims=True); vw = (q * w).sum(1, keepdims=True)
        expl = np.maximum(u.max(1) - vu[:, 0] + w.max(1) - vw[:, 0], 0.0)
        if self.objective == "exploit":
            f = expl
        elif self.objective == "indiff":
            f = ((p * (u - vu) ** 2).sum(1) + (np.maximum(u - vu, 0) ** 2).sum(1)
                 + (q * (w - vw) ** 2).sum(1) + (np.maximum(w - vw, 0) ** 2).sum(1))
        else:
            raise ValueError(self.objective)
        self.n_evals += len(pop)
        i = int(np.argmin(expl))
        if expl[i] < self.best_expl:
            self.best_expl = float(expl[i]); self.best_xy = (p[i].copy(), q[i].copy())
            self.history.append((time.perf_counter() - self._t0, self.n_evals, self.best_expl))
        return f

    def error(self, best_fitness):                            # used by the engine's stop rule: best exploitability seen so far
        return self.best_expl


def _br_step(P, pop, fit, a, b, rng):
    """Damped best-response step: (x, y) <- ((1-a) x + a BR(y), (1-a) y + a BR(x)), a log-uniform in [0.01, 0.5]."""
    p, q = P.decode(pop[a])
    u, w = P.action_values(p, q)
    alpha = np.exp(rng.uniform(np.log(0.01), np.log(0.5), (len(a), 1)))
    bp = np.zeros_like(p); bp[np.arange(len(a)), u.argmax(1)] = 1.0
    bq = np.zeros_like(q); bq[np.arange(len(a)), w.argmax(1)] = 1.0
    return np.hstack([np.log((1 - alpha) * p + alpha * bp + 1e-12), np.log((1 - alpha) * q + alpha * bq + 1e-12)])
