"""Three architectures that map (A, B, masks) -> (x, y), compared in Part II.

 MLPPad       : flattens the K x K padded payoff tensors. Simple, but fixed maximal size K and no built-in symmetry.
 ExchangeNet  : "exchangeable matrix" layers (Hartford et al. 2018): every cell is updated from itself, its row (mean/max), its
                column (mean/max) and the whole matrix. Permutation-equivariant, works for any m x n.
 AxialNet     : Transformer with attention along rows then along columns (axial attention). Permutation-equivariant, any m x n.
All models return probabilities (B, K) for the row player and (B, K) for the column player (zero on padded actions)."""
from __future__ import annotations
import torch
import torch.nn as nn
import torch.nn.functional as F

NEG = -1e9


def masked_softmax(logits, mask):
    return torch.softmax(logits.masked_fill(~mask, NEG), dim=-1) * mask


def _cell_mask(rm, cm):
    return rm[:, :, None] & cm[:, None, :]                                   # (B, K, K)


def _mean(Z, M, dim):                                                         # masked mean over a cell dimension
    Mf = M.unsqueeze(-1).float()
    return (Z * Mf).sum(dim) / Mf.sum(dim).clamp(min=1.0)


def _max(Z, M, dim):
    return Z.masked_fill(~M.unsqueeze(-1), NEG).max(dim).values


class MLPPad(nn.Module):
    name = "MLP-pad"

    def __init__(self, K, hidden=512, depth=3):
        super().__init__()
        self.K = K
        layers, d = [], 3 * K * K
        for _ in range(depth):
            layers += [nn.Linear(d, hidden), nn.ReLU()]; d = hidden
        self.body = nn.Sequential(*layers); self.out = nn.Linear(d, 2 * K)

    def forward(self, X, rm, cm):
        B, _, K, _ = X.shape
        assert K == self.K, f"MLPPad is built for K={self.K}, got K={K}"
        M = _cell_mask(rm, cm).float().unsqueeze(1)
        z = self.out(self.body(torch.cat([X * M, M], 1).flatten(1)))
        return masked_softmax(z[:, :K], rm), masked_softmax(z[:, K:], cm)


class _Heads(nn.Module):
    """Row logits from the row-pooled features, column logits from the column-pooled ones (mean and max pooling)."""
    def __init__(self, H):
        super().__init__()
        self.row = nn.Sequential(nn.Linear(2 * H, H), nn.ReLU(), nn.Linear(H, 1))
        self.col = nn.Sequential(nn.Linear(2 * H, H), nn.ReLU(), nn.Linear(H, 1))

    def forward(self, Z, rm, cm):
        M = _cell_mask(rm, cm)
        r = torch.cat([_mean(Z, M, 2), _max(Z, M, 2)], -1)                    # pooled over columns -> (B, K, 2H)
        c = torch.cat([_mean(Z, M, 1), _max(Z, M, 1)], -1)                    # pooled over rows    -> (B, K, 2H)
        return masked_softmax(self.row(r).squeeze(-1), rm), masked_softmax(self.col(c).squeeze(-1), cm)


class _ExchLayer(nn.Module):
    def __init__(self, H):
        super().__init__()
        self.lin = nn.Linear(6 * H, H); self.norm = nn.LayerNorm(H)

    def forward(self, Z, M):
        K = Z.shape[1]
        rmean, rmax = _mean(Z, M, 2), _max(Z, M, 2)                           # (B, K, H) per row
        cmean, cmax = _mean(Z, M, 1), _max(Z, M, 1)                           # (B, K, H) per column
        g = _mean(Z.flatten(1, 2), M.flatten(1), 1)                           # (B, H) whole matrix
        feats = torch.cat([Z, rmean[:, :, None].expand(-1, -1, K, -1), rmax[:, :, None].expand(-1, -1, K, -1),
                           cmean[:, None].expand(-1, K, -1, -1), cmax[:, None].expand(-1, K, -1, -1),
                           g[:, None, None].expand(-1, K, K, -1)], -1)
        return self.norm(Z + F.relu(self.lin(feats)))


class ExchangeNet(nn.Module):
    name = "Exchangeable"

    def __init__(self, H=64, layers=3):
        super().__init__()
        self.inp = nn.Linear(2, H); self.layers = nn.ModuleList([_ExchLayer(H) for _ in range(layers)]); self.heads = _Heads(H)

    def forward(self, X, rm, cm):
        M = _cell_mask(rm, cm)
        Z = self.inp(X.permute(0, 2, 3, 1))
        for l in self.layers:
            Z = l(Z, M)
        return self.heads(Z, rm, cm)


class _AxialLayer(nn.Module):
    def __init__(self, H, heads):
        super().__init__()
        self.n1, self.n2, self.n3 = nn.LayerNorm(H), nn.LayerNorm(H), nn.LayerNorm(H)
        self.att_r = nn.MultiheadAttention(H, heads, batch_first=True)
        self.att_c = nn.MultiheadAttention(H, heads, batch_first=True)
        self.ff = nn.Sequential(nn.Linear(H, 2 * H), nn.GELU(), nn.Linear(2 * H, H))

    def forward(self, Z, rm, cm):
        B, K, _, H = Z.shape
        # attention along each row: tokens = the columns of that row; padded columns are masked out as keys
        h = self.n1(Z).reshape(B * K, K, H)
        kpm = (~cm).repeat_interleave(K, 0)
        Z = Z + self.att_r(h, h, h, key_padding_mask=kpm, need_weights=False)[0].reshape(B, K, K, H)
        # attention along each column
        h = self.n2(Z).transpose(1, 2).reshape(B * K, K, H)
        kpm = (~rm).repeat_interleave(K, 0)
        Z = Z + self.att_c(h, h, h, key_padding_mask=kpm, need_weights=False)[0].reshape(B, K, K, H).transpose(1, 2)
        return Z + self.ff(self.n3(Z))


class AxialNet(nn.Module):
    name = "Axial-Transformer"

    def __init__(self, H=64, layers=2, heads=4):
        super().__init__()
        self.inp = nn.Linear(2, H); self.layers = nn.ModuleList([_AxialLayer(H, heads) for _ in range(layers)])
        self.norm = nn.LayerNorm(H); self.heads = _Heads(H)

    def forward(self, X, rm, cm):
        Z = self.inp(X.permute(0, 2, 3, 1))
        for l in self.layers:
            Z = l(Z, rm, cm)
        return self.heads(self.norm(Z), rm, cm)


def build(name, K_mlp=12):
    return {"mlp": lambda: MLPPad(K_mlp), "exchange": ExchangeNet, "axial": AxialNet}[name]()
