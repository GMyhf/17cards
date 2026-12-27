"""Shared P6 actor components. All seats and phases use the same public state."""
from __future__ import annotations

import torch
from torch import nn

from ddz.env.types import NUM_RANKS
from ddz.nn.policy import StateTrunk
from ddz.obs.schema import ACTION_FLOAT_DIM, CARDS_DIM


def multiplicities(x, levels):
    """Unary encoding of rank counts (input is scaled by 1/4)."""
    return (x.unsqueeze(-1) >= levels).flatten(1).to(x.dtype)


class RoleTrunk(StateTrunk):
    """Condition the shared representation on the relative landlord seat."""

    def __init__(self, in_dim: int, trunk_dim: int, num_res_blocks: int, *, counts=False) -> None:
        extra = CARDS_DIM * 4 + 3 * 20 if counts else 0
        super().__init__(in_dim + extra, trunk_dim, num_res_blocks)
        self.counts = counts
        if counts:
            self.register_buffer('levels', torch.arange(1, 5) / 4, persistent=False)
            self.register_buffer('sizes', torch.arange(1, 21), persistent=False)
        self.norm = nn.LayerNorm(trunk_dim)
        self.role_affine = nn.Linear(3, 2 * trunk_dim, bias=False)
        nn.init.normal_(self.role_affine.weight, std=0.02)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.counts:
            cards = multiplicities(x[:, :CARDS_DIM], self.levels)
            sizes = (x[:, CARDS_DIM + 23:CARDS_DIM + 26] * 20).round()
            bits = (sizes.unsqueeze(-1) >= self.sizes).flatten(1).to(x.dtype)
            x = torch.cat((x, cards, bits), 1)
        h = self.norm(super().forward(x))
        # public[15:18] is one-hot after assignment and all zeros during bidding.
        role = x[:, CARDS_DIM + 15:CARDS_DIM + 18]
        gain, bias = self.role_affine(role).chunk(2, dim=-1)
        return h * (1 + gain) + bias


class UnifiedPlayHead(nn.Module):
    """Score each legal action and the resulting hand as a single candidate."""

    use_hand_after = True

    def __init__(self, trunk_dim: int, action_dim: int, hand_after_dim: int, *, counts=False) -> None:
        super().__init__()
        self.counts = counts
        if counts:
            self.register_buffer('levels', torch.arange(1, 5) / 4, persistent=False)
        extra = 2 * NUM_RANKS * 4 if counts else 0
        self.query = nn.Linear(trunk_dim, action_dim)
        self.candidate = nn.Sequential(
            nn.Linear(ACTION_FLOAT_DIM + NUM_RANKS + extra, hand_after_dim),
            nn.SiLU(),
            nn.Linear(hand_after_dim, action_dim),
        )
        self.scale = action_dim ** -0.5

    def forward(self, h: torch.Tensor, owner: torch.Tensor, action_feat: torch.Tensor,
                rem_feat: torch.Tensor) -> torch.Tensor:
        q = self.query(h)[owner]
        features = [action_feat, rem_feat]
        if self.counts:
            features.extend((multiplicities(action_feat[:, :NUM_RANKS], self.levels),
                             multiplicities(rem_feat, self.levels)))
        e = self.candidate(torch.cat(features, dim=-1))
        return (q * e).sum(dim=-1, dtype=torch.float32) * self.scale
