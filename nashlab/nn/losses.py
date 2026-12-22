"""Losses. The natural one for this problem is the (differentiable) exploitability: it is the quantity that is 0 exactly at a Nash
equilibrium, so it does not require choosing ONE equilibrium among several as a target (supervised losses do)."""
import torch


def payoffs(px, py, X):
    u = torch.einsum("bij,bj->bi", X[:, 0], py)               # row player's expected payoff of each pure action
    w = torch.einsum("bij,bi->bj", X[:, 1], px)               # column player's
    return u, w


def exploitability(px, py, X, rm, cm):
    """Per-game exploitability: (max_i u_i - x.u) + (max_j w_j - y.w). Payoffs are in [0,1], so it lies in [0, 2]."""
    u, w = payoffs(px, py, X)
    NEG = -1e9
    return (u.masked_fill(~rm, NEG).max(1).values - (px * u).sum(1)) + (w.masked_fill(~cm, NEG).max(1).values - (py * w).sum(1))


def cross_entropy(px, py, xl, yl):
    """Supervised: -sum_i x*_i log x_i - sum_j y*_j log y_j against the reference equilibrium (Lemke-Howson)."""
    return -(xl * torch.log(px + 1e-9)).sum(1) - (yl * torch.log(py + 1e-9)).sum(1)


def get_loss(name):
    if name == "expl":
        return lambda px, py, b: exploitability(px, py, b["X"], b["RM"], b["CM"]).mean()
    if name == "sup":
        return lambda px, py, b: cross_entropy(px, py, b["XL"], b["YL"]).mean()
    if name == "mix":                                           # supervised guidance + exploitability
        return lambda px, py, b: (exploitability(px, py, b["X"], b["RM"], b["CM"]) + 0.1 * cross_entropy(px, py, b["XL"], b["YL"])).mean()
    raise ValueError(name)
