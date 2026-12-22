"""Part II - training / test sets of (payoff matrices -> mixed Nash equilibrium).
Input representation: both payoff matrices rescaled to [0,1] (equilibria are invariant under positive affine maps of each
player's payoffs), zero-padded to K x K and accompanied by row / column validity masks (variable sizes)."""
from __future__ import annotations
import numpy as np
from ..games import (random_covariant, random_integer, known_games, cyclic_game, normalize_payoffs, exploitability)
from ..lemke_howson import lemke_howson

FAMILIES = ["covariant", "uniform", "integer", "known"]


def augment(A, B, x, y, rng):
    """Equilibrium-preserving transformations: row/column permutations, player swap, positive affine rescaling."""
    m, n = A.shape
    pr, pc = rng.permutation(m), rng.permutation(n)
    A, B = A[np.ix_(pr, pc)], B[np.ix_(pr, pc)]
    if x is not None:
        x, y = x[pr], y[pc]
    if rng.random() < 0.5:                                    # swap the players
        A, B = B.T.copy(), A.T.copy()
        if x is not None:
            x, y = y, x
    a1, a2 = rng.uniform(0.3, 3.0, 2); b1, b2 = rng.uniform(-2, 2, 2)
    return a1 * A + b1, a2 * B + b2, x, y


def _equilibrium(A, B):
    """Label = Lemke-Howson equilibrium (label 0), checked; None if numerically unreliable."""
    try:
        x, y, _ = lemke_howson(A, B, k=0)
    except Exception:
        return None
    An, Bn = normalize_payoffs(A, B)
    return (x, y) if exploitability(An, Bn, x, y) < 1e-7 else None


def sample_game(rng, m, n, family, rho=None):
    if family == "covariant":
        r = rng.uniform(-1, 1) if rho is None else rho
        A, B = random_covariant(m, n, r, rng); return A, B, None, None
    if family == "uniform":
        return rng.uniform(0, 1, (m, n)), rng.uniform(0, 1, (m, n)), None, None
    if family == "integer":
        A, B = random_integer(m, n, rng); return A, B, None, None
    raise ValueError(family)


def make_dataset(N, size_range=(2, 8), seed=0, weights=(0.5, 0.2, 0.2, 0.1), rho=None, K=None, square=False,
                 exclude_known=("blotto_3",), use_known=True):
    """N games with sizes m, n ~ U{size_range}. Returns dict of padded arrays (float32)."""
    rng = np.random.default_rng(seed)
    lo, hi = size_range; K = K or hi
    kn = {k: v for k, v in known_games().items() if k not in exclude_known}
    names = list(kn)
    w = np.array(weights if use_known else (*weights[:3], 0.0), float); w /= w.sum()
    X = np.zeros((N, 2, K, K), np.float32); RM = np.zeros((N, K), bool); CM = np.zeros((N, K), bool)
    XL = np.zeros((N, K), np.float32); YL = np.zeros((N, K), np.float32)
    fam_id = np.zeros(N, np.int8); sizes = np.zeros((N, 2), np.int16); i = 0
    while i < N:
        fam = FAMILIES[rng.choice(len(FAMILIES), p=w)]
        if fam == "known":
            nm = names[rng.integers(len(names))]; A, B, x, y = kn[nm]
            if x is None:
                eq = _equilibrium(A, B)
                if eq is None: continue
                x, y = eq
            A, B, x, y = augment(A, B, x, y, rng)
        else:
            m = int(rng.integers(lo, hi + 1)); n = m if square else int(rng.integers(lo, hi + 1))
            A, B, _, _ = sample_game(rng, m, n, fam, rho)
            eq = _equilibrium(A, B)
            if eq is None: continue
            x, y = eq
        m, n = A.shape
        if m > K or n > K: continue
        An, Bn = normalize_payoffs(A, B)
        X[i, 0, :m, :n] = An; X[i, 1, :m, :n] = Bn; RM[i, :m] = True; CM[i, :n] = True
        XL[i, :m] = x; YL[i, :n] = y; fam_id[i] = FAMILIES.index(fam); sizes[i] = (m, n); i += 1
    return dict(X=X, RM=RM, CM=CM, XL=XL, YL=YL, fam=fam_id, sizes=sizes)


def make_known_ood(K=16):
    """Known games with known equilibria larger than the training sizes: cyclic RPS-like games (uniform equilibrium) and Blotto."""
    out = []
    for n in (7, 9, 11, 13, 15):
        A, B = cyclic_game(n); out.append((f"cyclic_{n}", A, B, np.ones(n) / n, np.ones(n) / n))
    from ..games import colonel_blotto
    A, B = colonel_blotto(3); eq = _equilibrium(A, B); out.append(("blotto_3 (10x10)", A, B, *eq))
    A, B = colonel_blotto(4); eq = _equilibrium(A, B); out.append(("blotto_4 (15x15)", A, B, *eq))
    return out


def pack(games, K):
    """List of (A, B, x, y) -> padded dict (used for custom / known games)."""
    N = len(games)
    X = np.zeros((N, 2, K, K), np.float32); RM = np.zeros((N, K), bool); CM = np.zeros((N, K), bool)
    XL = np.zeros((N, K), np.float32); YL = np.zeros((N, K), np.float32); sizes = np.zeros((N, 2), np.int16)
    for i, (A, B, x, y) in enumerate(games):
        m, n = A.shape; An, Bn = normalize_payoffs(A, B)
        X[i, 0, :m, :n] = An; X[i, 1, :m, :n] = Bn; RM[i, :m] = True; CM[i, :n] = True
        if x is not None: XL[i, :m] = x; YL[i, :n] = y
        sizes[i] = (m, n)
    return dict(X=X, RM=RM, CM=CM, XL=XL, YL=YL, fam=np.zeros(N, np.int8), sizes=sizes)


def pad_to(ds, K):
    """Re-pad a dataset to a larger K (needed by fixed-size models such as the padded MLP)."""
    k0 = ds["X"].shape[-1]
    if k0 == K: return ds
    assert K > k0
    N = len(ds["X"]); out = dict(ds)
    X = np.zeros((N, 2, K, K), np.float32); X[:, :, :k0, :k0] = ds["X"]; out["X"] = X
    for key in ("RM", "CM", "XL", "YL"):
        a = np.zeros((N, K), ds[key].dtype); a[:, :k0] = ds[key]; out[key] = a
    return out
