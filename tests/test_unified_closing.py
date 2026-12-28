"""Forced-pass certificates are a root decision only."""
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from ddz import _ddz_cpp, _ddz_search_cpp
from ddz.env.rules import parse_cards_text
from ddz.env.types import Action, Phase
from ddz.nn.certified import RULE, certificate_mask, certified_root, choose_certified
from ddz.nn.model import Model, load_arch_config
from ddz.train.arena import greedy


def hand(unseen="55678TJQ"):
    cards = np.zeros((7, 15), np.uint8)
    cards[0], cards[6] = parse_cards_text("333344"), parse_cards_text(unseen)
    public = np.zeros(109, np.uint8)
    public[[3, 4, 15, 22, 38, 40, 43, 46]] = 1
    public[23:26] = (6, 4, 4)
    rec = _ddz_cpp.generate_legal_play_moves(cards[0], bytes(19), True, RULE)
    view = SimpleNamespace(rule_id=RULE, phase=Phase.PLAY, cards=cards, public=public)
    return view, rec


def test_public_batch_equals_single_without_python_planners(monkeypatch):
    def forbidden(*args, **kwargs):
        pytest.fail("P5 planner invoked")

    for mod in ("rocket", "rocket_follow", "rocket_timing", "closing"):
        monkeypatch.setattr(f"ddz.nn.{mod}.closing_moves", forbidden)
    a, rec = hand()
    b, _ = hand("55678TXD")
    n = len(rec)
    cards = np.stack([a.cards, b.cards, a.cards, a.cards])
    pub = np.stack([a.public]*4)
    pub[2, 3] = 0
    data = (cards, pub, np.concatenate([rec]*3+[rec[:1]]), np.array([0, n, 2*n, 3*n, 3*n+1]))
    real = _ddz_search_cpp.closing_moves
    calls = []

    def observe(*args, **kw):
        assert kw == dict(allow_lower_bombs=False, recapture=False, landlord_chain=0)
        calls.append(len(args[0]))
        return real(*args, **kw)

    monkeypatch.setattr(_ddz_search_cpp, 'closing_moves', observe)
    assert not certificate_mask(*data, rule_id=RULE).any() and not calls
    mask = certificate_mask(*data, rule_id=RULE, mode="forced_v1")
    assert calls == [2] and not mask[n:].any()
    bomb, = np.flatnonzero(mask)
    assert rec[bomb, 15] == 13
    actions = [Action.from_array(r) for r in rec]
    logits = np.zeros(n, np.float32)
    for hidden in (None, object()):
        a.private = hidden
        assert certified_root(a, actions, logits, mode="forced_v1") == bomb
    assert certified_root(b, actions, logits, mode="forced_v1") is None
    assert certified_root(a, actions, logits) is None
    with pytest.raises(ValueError):
        certificate_mask(*data, rule_id="dz_fixed_v1", mode="forced_v1")
    with pytest.raises(ValueError):
        certificate_mask(*data[:3], np.array([0, n, n, 3*n, 3*n+1]), rule_id=RULE, mode="forced_v1")


def test_no_sentinel_or_score_mutation():
    scores = np.array([1, -3e8, -3e8, 4, 5, 5], np.float32)
    before = scores.tobytes()
    allowed = np.array([0, 1, 1, 0, 0, 0], np.uint8)
    picks, solved = choose_certified(scores, np.array([0, 3, 6]), allowed)
    assert picks.tolist() == [1, 1] and solved.tolist() == [True, False]
    assert scores.tobytes() == before
    assert choose_certified(scores[:3], np.array([0, 3]), allowed[:3], tie_order=[0, 2, 1])[0][0] == 2
    scores[0] = np.nan
    with pytest.raises(ValueError):
        choose_certified(scores, np.array([0, 3, 6]), allowed)


def test_no_certificate_and_bid_are_bitwise_unchanged():
    from ddz.env.env import Env
    from ddz.cli.check_opponents import observation
    env = Env()
    env.reset(10, RULE)
    _, bid = observation(env, env.pending()[0])
    bid = {k: v.copy() for k, v in bid.items()}
    view, rec = hand("55678TXD")
    play = dict(cards=view.cards[None], public=view.public[None], legal_rec=rec,
                hist=np.zeros((1, 1, 20), np.uint8), mask=np.zeros((1, 1), bool),
                offsets=np.array([0, len(rec)], np.int32))
    actor = Model(load_arch_config("unified_v1")).export_policy().eval()
    before = [p.detach().clone() for p in actor.parameters()]
    stats = [dict(decisions=0, certified=0, changed=0) for _ in range(3)]
    for b in (play, bid):
        raw = greedy(actor, b, 'cpu', False, False)
        b['private'] = object()
        actual = greedy(actor, b, 'cpu', False, False, closing_stats=stats)
        assert raw.tobytes() == actual.tobytes()
    assert stats[0] == dict(decisions=1, certified=0, changed=0)
    assert all(torch.equal(s, p) for s, p in zip(before, actor.parameters(), strict=True))


def test_search_stops_at_proof_even_when_prior_differs(monkeypatch):
    from ddz.search.deadline import SearchPolicy, load_search_profile
    from ddz.search.watchdog import TimedSearch
    actor = Model(load_arch_config("unified_v1")).export_policy().eval()
    view, rec = hand()
    legal = [Action.from_array(r) for r in rec]
    profile = load_search_profile("adaptive3")
    engine = SearchPolicy(actor, profile, device="cpu", closing_mode="forced_v1")
    monkeypatch.setattr(engine, "_root_forward", lambda *_: (np.zeros(len(rec)), np.zeros((15, 3))))
    d = engine.analyze(view, legal)
    assert d.mode == "certified_close" and d.action.raw[15] == 13 and d.worlds_completed == 0
    assert d.certificate_changed and not d.switched_from_prior
    with TimedSearch(actor, profile, 'cpu', closing_mode="forced_v1") as worker:
        fallback = worker.analyze(view, legal, deadline_ns=0)
        assert fallback.mode == 'fallback_env' and fallback.action == d.action
    with pytest.raises(ValueError):
        SearchPolicy(actor, profile, device="cpu", finish_guard=True, closing_mode="forced_v1")


def test_invalid_cpp_mask_rejected(monkeypatch):
    a, rec = hand()
    monkeypatch.setattr(_ddz_search_cpp, "closing_moves", lambda *a, **kw: np.array([1], np.uint8))
    with pytest.raises(ValueError, match='mask'):
        certificate_mask(a.cards[None], a.public[None], rec, np.array([0, len(rec)]),
                         rule_id=RULE, mode="forced_v1")
