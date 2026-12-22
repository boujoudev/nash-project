"""Support enumeration: exact, exponential. Supports are tried by increasing size; the first equilibrium is returned."""
from __future__ import annotations
import itertools, time
import numpy as np


def support_enumeration(A, B, find_all=False, tol=1e-9, time_limit=None):
    A = np.asarray(A, float); B = np.asarray(B, float)
    m, n = A.shape
    t0 = time.perf_counter(); sols = []; tried = 0
    for k in range(1, min(m, n) + 1):
        rhs = np.zeros(k + 1); rhs[k] = 1.0
        for I in itertools.combinations(range(m), k):
            Ii = list(I)
            for J in itertools.combinations(range(n), k):
                tried += 1
                if time_limit is not None and (tried & 255) == 0 and time.perf_counter() - t0 > time_limit:
                    return sols, tried, True
                Jj = list(J)
                M = np.zeros((k + 1, k + 1)); M[:k, :k] = A[np.ix_(Ii, Jj)]; M[:k, k] = -1.0; M[k, :k] = 1.0
                try:
                    s = np.linalg.solve(M, rhs)
                except np.linalg.LinAlgError:
                    continue
                y, v = s[:k], s[k]
                if (y < -tol).any():
                    continue
                M2 = np.zeros((k + 1, k + 1)); M2[:k, :k] = B[np.ix_(Ii, Jj)].T; M2[:k, k] = -1.0; M2[k, :k] = 1.0
                try:
                    s2 = np.linalg.solve(M2, rhs)
                except np.linalg.LinAlgError:
                    continue
                x, w = s2[:k], s2[k]
                if (x < -tol).any():
                    continue
                yf = np.zeros(n); yf[Jj] = y; xf = np.zeros(m); xf[Ii] = x
                if (A @ yf).max() > v + tol or (xf @ B).max() > w + tol:
                    continue
                sols.append((xf, yf))
                if not find_all:
                    return sols, tried, False
    return sols, tried, False
