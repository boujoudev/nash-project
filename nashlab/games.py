"""Bimatrix games (A = row player's payoffs, B = column player's), generators, known games and the exploitability metric."""
from __future__ import annotations
import itertools
import numpy as np


# ----------------------------------------------------------------------------- metrics / invariances
def exploitability(A, B, x, y):
    """Total gain available by deviating to a best response (0 <=> (x, y) is a Nash equilibrium)."""
    return float((A @ y).max() - x @ A @ y + (x @ B).max() - x @ B @ y)


def normalize_payoffs(A, B):
    """Positive affine map of each player's payoffs onto [0, 1]. Nash equilibria are invariant under it."""
    out = []
    for M in (A, B):
        lo, hi = M.min(), M.max()
        out.append((M - lo) / (hi - lo) if hi > lo else np.zeros_like(M))
    return out[0], out[1]


# ----------------------------------------------------------------------------- generators
def random_general(m, n=None, seed=0):                         # i.i.d. uniform payoffs (GAMUT "RandomGame")
    rng = np.random.default_rng(seed); n = n or m
    return rng.uniform(0, 1, (m, n)), rng.uniform(0, 1, (m, n))


def random_zero_sum(m, n=None, seed=0):
    rng = np.random.default_rng(seed); n = n or m
    A = rng.uniform(-1, 1, (m, n)); return A, -A


def random_coordination(m, n=None, seed=0):                    # identical interests (potential game)
    rng = np.random.default_rng(seed); n = n or m
    A = rng.uniform(0, 1, (m, n)); return A, A.copy()


def random_covariant(m, n, rho, rng):
    """Gaussian payoffs with correlation rho between A_ij and B_ij (rho=-1: zero-sum, rho=+1: coordination)."""
    A = rng.normal(size=(m, n))
    B = rho * A + np.sqrt(max(1 - rho ** 2, 0.0)) * rng.normal(size=(m, n))
    return A, B


def random_integer(m, n, rng, levels=5):                       # many ties: pure equilibria and (near-)degenerate games
    return rng.integers(0, levels, (m, n)).astype(float), rng.integers(0, levels, (m, n)).astype(float)


# ----------------------------------------------------------------------------- known games
def matching_pennies():
    A = np.array([[1.0, -1.0], [-1.0, 1.0]]); return A, -A


def rock_paper_scissors():
    A = np.array([[0.0, -1, 1], [1, 0, -1], [-1, 1, 0]]); return A, -A


def rps_lizard_spock():                                        # 5 actions, uniform equilibrium
    A = np.zeros((5, 5))
    for i in range(5):
        A[i, (i + 1) % 5] = -1; A[i, (i + 2) % 5] = -1; A[i, (i - 1) % 5] = 1; A[i, (i - 2) % 5] = 1
    return A, -A


def chicken():
    A = np.array([[0.0, -1], [1, -10]]); return A, A.T.copy()


def battle_of_the_sexes():
    return np.array([[2.0, 0], [0, 1]]), np.array([[1.0, 0], [0, 2]])


def prisoners_dilemma():
    A = np.array([[3.0, 0], [5, 1]]); return A, A.T.copy()


def stag_hunt():
    A = np.array([[4.0, 0], [3, 3]]); return A, A.T.copy()


def shapley():
    A = np.array([[0.0, 0, 1], [1, 0, 0], [0, 1, 0]]); B = np.array([[0.0, 1, 0], [0, 0, 1], [1, 0, 0]])
    return A, B


def colonel_blotto(soldiers, fields=3):
    acts = [a for a in itertools.product(range(soldiers + 1), repeat=fields) if sum(a) == soldiers]
    P = np.array(acts)
    A = np.sign(P[:, None, :] - P[None, :, :]).sum(-1).astype(float)
    return A, -A


# name -> (game, fully-mixed equilibrium (x*, y*) or None if only checked numerically)
def known_games():
    out = {}
    A, B = matching_pennies();        out["matching_pennies"] = (A, B, np.array([.5, .5]), np.array([.5, .5]))
    A, B = rock_paper_scissors();     out["rock_paper_scissors"] = (A, B, np.ones(3) / 3, np.ones(3) / 3)
    A, B = rps_lizard_spock();        out["rps_lizard_spock"] = (A, B, np.ones(5) / 5, np.ones(5) / 5)
    A, B = shapley();                 out["shapley"] = (A, B, np.ones(3) / 3, np.ones(3) / 3)
    A, B = chicken();                 out["chicken"] = (A, B, np.array([.9, .1]), np.array([.9, .1]))
    A, B = battle_of_the_sexes();     out["battle_of_the_sexes"] = (A, B, np.array([2 / 3, 1 / 3]), np.array([1 / 3, 2 / 3]))
    A, B = stag_hunt();               out["stag_hunt"] = (A, B, np.array([.75, .25]), np.array([.75, .25]))
    A, B = prisoners_dilemma();       out["prisoners_dilemma"] = (A, B, np.array([0., 1.]), np.array([0., 1.]))   # unique, pure
    A, B = colonel_blotto(3);         out["blotto_3"] = (A, B, None, None)
    return out


def cyclic_game(n):
    """Generalised rock-paper-scissors (n odd): action i beats the (n-1)/2 next actions. Zero-sum, unique equilibrium = uniform."""
    A = np.zeros((n, n)); h = (n - 1) // 2
    for i in range(n):
        for d in range(1, h + 1):
            A[i, (i + d) % n] = 1; A[i, (i - d) % n] = -1
    return A, -A
