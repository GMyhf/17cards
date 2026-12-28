"""Optional, public-only forced-pass certificates. Never used inside a policy."""
from __future__ import annotations

import numpy as np

from ddz import _ddz_search_cpp
from ddz.env.types import Phase

RULE = "classic_rob_v1"


def _widths(offsets, n):
    if (offsets.ndim != 1 or offsets.dtype.kind != 'i' or len(offsets) < 2
            or offsets[0] != 0 or offsets[-1] != n or (offsets[:-1] >= offsets[1:]).any()):
        raise ValueError("Invalid closing offsets")
    return np.diff(offsets)


def certificate_mask(cards, public, rec, offsets, *, rule_id, mode="off"):
    """One C++ call on discretionary PLAY rows only. Scatter back to original CSR."""
    out = np.zeros(len(rec), np.uint8)
    if mode == "off":
        return out
    if mode != "forced_v1" or rule_id != RULE:
        raise ValueError("Unsupported closing mode or rule")
    widths = _widths(offsets, len(rec))
    if (cards.shape != (len(widths), 7, 15) or public.shape != (len(widths), 109)
            or rec.shape != (len(rec), 19) or any(x.dtype != np.uint8 for x in (cards, public, rec))):
        raise ValueError("Invalid closing inputs")
    rows = (public[:, 3] == 1) & (widths > 1)
    if not rows.any():
        return out
    acts = np.repeat(rows, widths)
    mask = _ddz_search_cpp.closing_moves(
        cards[rows], public[rows], rec[acts], np.r_[0, widths[rows].cumsum()],
        allow_lower_bombs=False, recapture=False, landlord_chain=0)
    if mask.dtype != np.uint8 or mask.shape != (int(acts.sum()),) or (mask > 1).any():
        raise ValueError("Invalid closing mask")
    out[acts] = mask
    return out


def choose_certified(scores, offsets, allowed, *, tie_order=None):
    """Use first legal for arena ties, or the supplied canonical action keys at a root."""
    widths = _widths(offsets, len(scores))
    if (scores.ndim != 1 or allowed.shape != scores.shape or not np.isfinite(scores).all()
            or not np.isin(allowed, (0, 1)).all()):
        raise ValueError("Invalid certificate or score")
    starts = offsets[:-1]
    solved = np.maximum.reduceat(allowed, starts).astype(bool)
    eligible = np.flatnonzero(allowed | ~np.repeat(solved, widths))
    if tie_order is not None:
        if len(widths) != 1 or len(tie_order) != len(scores):
            raise ValueError("Expected one ordered root")
        best = min(eligible, key=lambda i: (-float(scores[i]), tie_order[i]))
        return np.array([best], np.int32), solved
    # Reduce the selected sub-CSR, without touching the model's scores.
    boundaries = np.searchsorted(eligible, offsets)
    maxima = np.maximum.reduceat(scores[eligible], boundaries[:-1])
    best = np.where(scores[eligible] == np.repeat(maxima, np.diff(boundaries)), eligible, len(scores))
    return (np.minimum.reduceat(best, boundaries[:-1]) - starts).astype(np.int32), solved


def certified_root(view, legal, logits, *, mode="off"):
    if mode == "off" or view.phase != Phase.PLAY or len(legal) == 1:
        return None
    rec = np.frombuffer(b"".join(a.raw for a in legal), np.uint8).reshape(-1, 19)
    offsets = np.array([0, len(legal)], np.int64)
    allowed = certificate_mask(view.cards[None], view.public[None], rec, offsets,
                               rule_id=view.rule_id, mode=mode)
    picks, solved = choose_certified(logits, offsets, allowed, tie_order=[a.key for a in legal])
    return int(picks[0]) if solved[0] else None
