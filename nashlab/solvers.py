"""Exact solvers (reference / labels) and the support-indifference linear system used for refinement."""
from __future__ import annotations
import numpy as np
from .lemke_howson import lemke_howson
from .support_enumeration import support_enumeration
from .games import exploitability

__all__ = ["lemke_howson", "support_enumeration", "solve_on_support", "refine_by_support", "reference_equilibrium"]


def solve_on_support(A, B, Sx, Sy, tol=1e-9):
    """Solve the indifference system for supports (Sx, Sy) with |Sx| = |Sy| = k:
         sum_j A[i, j] y_j = v   for i in Sx,  sum_j y_j = 1      (makes the row player indifferent)
         sum_i B[i, j] x_i = w   for j in Sy,  sum_i x_i = 1      (makes the column player indifferent)
    Returns (x, y) if the solution is non-negative, else None."""
    k = len(Sx)
    if k == 0 or len(Sy) != k:
        return None
    rhs = np.zeros(k + 1); rhs[k] = 1.0
    M1 = np.zeros((k + 1, k + 1)); M1[:k, :k] = A[np.ix_(Sx, Sy)]; M1[:k, k] = -1.0; M1[k, :k] = 1.0
    M2 = np.zeros((k + 1, k + 1)); M2[:k, :k] = B[np.ix_(Sx, Sy)].T; M2[:k, k] = -1.0; M2[k, :k] = 1.0
    try:
        y = np.linalg.solve(M1, rhs)[:k]; x = np.linalg.solve(M2, rhs)[:k]
    except np.linalg.LinAlgError:
        return None
    if (x < -tol).any() or (y < -tol).any():
        return None
    xf = np.zeros(A.shape[0]); yf = np.zeros(A.shape[1])
    xf[Sx] = np.maximum(x, 0); yf[Sy] = np.maximum(y, 0)
    return xf / xf.sum(), yf / yf.sum()


def refine_by_support(A, B, x, y, tau=1e-3):
    """Polish an approximate equilibrium: read the supports off (x, y), solve the exact indifference system on them and keep
    the result only if it is a better (lower-exploitability) equilibrium candidate. Returns (x, y, improved)."""
    Sx = np.nonzero(x > tau)[0]; Sy = np.nonzero(y > tau)[0]
    sol = solve_on_support(A, B, Sx, Sy)
    if sol is None:
        return x, y, False
    if exploitability(A, B, *sol) < exploitability(A, B, x, y):
        return sol[0], sol[1], True
    return x, y, False


def reference_equilibrium(A, B, k=0):
    """One exact equilibrium by Lemke-Howson (used as label and as the 'exact solver' baseline)."""
    x, y, piv = lemke_howson(A, B, k=k)
    return x, y
