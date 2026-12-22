"""
Lemke-Howson algorithm for a mixed-strategy Nash equilibrium of a bimatrix game (A, B)  -  NumPy only.

Complementary pivoting on the two tableaux of von Stengel (Handbook of Game Theory, ch. 45):
    T1 :  r + A y = 1      (variables r_1..r_m, y_1..y_n)
    T2 :  s + B^T x = 1    (variables x_1..x_m, s_1..s_n)       with positive payoffs.
Label i (1..m+n) belongs to x_i / r_i for i <= m and to y_j / s_j for i = m + j. Starting from the artificial
equilibrium (0, 0), label k is dropped and the path is followed until k re-appears.  Degeneracy is handled with the
lexicographic minimum-ratio rule.  Returns the equilibrium and the number of pivots.
"""
from __future__ import annotations
import numpy as np


def lemke_howson(A, B, k=0, tol=1e-11, max_pivots=2_000_000):
    A = np.asarray(A, float); B = np.asarray(B, float)
    m, n = A.shape
    shift = 1.0 - min(A.min(), B.min())
    A = A + shift; B = B + shift                                  # strictly positive payoffs
    T1 = np.hstack([np.eye(m), A, np.ones((m, 1))])               # columns: r (m), y (n), rhs
    T2 = np.hstack([B.T, np.eye(n), np.ones((n, 1))])             # columns: x (m), s (n), rhs
    tabs = [T1, T2]
    bases = [list(range(m)), list(range(m, m + n))]
    inits = [list(range(m)), list(range(m, m + n))]               # initial identity columns (lexicographic rule)
    cur = 1 if k < m else 0                                       # tableau in which variable k is non-basic
    e, pivots = k, 0
    while True:
        T, basis, init = tabs[cur], bases[cur], inits[cur]
        col = T[:, e]
        rows = np.nonzero(col > tol)[0]
        if len(rows) == 0:
            raise RuntimeError("unbounded ray: payoffs must be positive")
        ratios = T[rows, -1] / col[rows]
        rmin = ratios.min()
        cand = rows[ratios <= rmin + tol * max(1.0, abs(rmin))]
        if len(cand) > 1:                                         # lexicographic tie-break
            for j in init:
                vals = T[cand, j] / col[cand]
                cand = cand[vals <= vals.min() + tol]
                if len(cand) == 1:
                    break
        r = int(cand[0])
        T[r] /= T[r, e]
        mask = np.arange(T.shape[0]) != r
        T[mask] -= np.outer(T[mask, e], T[r])
        leaving, basis[r] = basis[r], e
        pivots += 1
        if leaving == k or pivots >= max_pivots:
            break
        cur, e = 1 - cur, leaving
    y = np.zeros(n)
    for row, var in enumerate(bases[0]):
        if var >= m:
            y[var - m] = tabs[0][row, -1]
    x = np.zeros(m)
    for row, var in enumerate(bases[1]):
        if var < m:
            x[var] = tabs[1][row, -1]
    return x / x.sum(), y / y.sum(), pivots
