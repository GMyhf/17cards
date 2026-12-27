"""Training-only supervision of a farmer's partner from the public encoding."""
from __future__ import annotations

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


def partner_targets(rows):
    """Build labels before shuffling the chronological PID 0 replay.

    Private planes are next seat, previous seat, hidden bottom. During play
    exactly one of the first two seats is our partner if we are a farmer.
    No label for the next decision when the partner is external or never acts.
    """
    def array(key):
        return np.asarray(rows[key] if isinstance(rows, dict) else getattr(rows, key))

    pub, priv = array('public'), array('private')
    seats, episode, deal = array('seats'), array('episode_ids'), array('redeal_idxs')
    offset = array('offsets')
    action = array('legal_rec')[offset[:-1] + array('picks'), 15]
    farmer = (pub[:, 3] == 1) & (pub[:, 15] == 0)
    idx = np.arange(len(pub))
    rel = pub[:, 16]
    hand, landlord = priv[idx, rel], priv[idx, 1 - rel]
    # A, 2, small joker and big joker jointly, including rank multiplicities.
    joint = ((hand[:, 11] * 5 + hand[:, 12]) * 2 + hand[:, 13]) * 2 + hand[:, 14]
    rocket = hand[:, 13:].all(1)
    flags = [hand[:, :13] == 4, rocket[:, None]]
    ranks = np.arange(1, 16)
    for copies, length in ((1, 5), (2, 3), (3, 2)):
        # Control of a group of equal rank, plus consecutive group structures.
        own = ((hand >= copies) * ranks).max(1)
        other = ((landlord >= copies) * ranks).max(1)
        runs = np.lib.stride_tricks.sliding_window_view(hand[:, :12], length, axis=1)
        flags.append(np.column_stack((own > other, (runs >= copies).all(2).any(1))))
    # In a three-seat game the partner's next turn is one or two rows
    # away. Never cross an episode, redeal or unrecorded external seat.
    intent = np.full(len(pub), -1, dtype=np.int16)
    mate = (seats + 1 + rel) % 3
    for k in (1, 2):
        match = ((episode[:-k] == episode[k:]) & (deal[:-k] == deal[k:])
                 & (mate[:-k] == seats[k:]) & (np.diff(offset)[k:] > 1)
                 & farmer[:-k] & farmer[k:])
        intent[np.flatnonzero(match)] = action[k:][match]
    return np.column_stack((farmer, joint, intent, *flags)).astype(np.int16)


class PartnerHead(nn.Module):
    """Joint holdings, next chosen move kind, bombs, control and sequences."""
    def __init__(self, width):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(width, 192), nn.SiLU(), nn.Linear(192, 100 + 15 + 20))

    def forward(self, h):
        return self.net(h).float().split((100, 15, 20), -1)

    def loss(self, h, labels):
        joint, move, shape = self(h)
        active = labels[:, 0].float()
        count = active.sum().clamp_min(1.)
        cards = F.cross_entropy(joint, labels[:, 1].long(), reduction='none')
        structure = F.binary_cross_entropy_with_logits(shape, labels[:, 3:].float(), reduction='none')
        next_kind = F.cross_entropy(move, labels[:, 2].long(), ignore_index=-1, reduction='sum')
        intent = next_kind / (labels[:, 2] >= 0).sum().clamp_min(1)
        return ((cards + structure.mean(1)) * active).sum() / count + intent
