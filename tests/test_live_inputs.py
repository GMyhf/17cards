import pytest
import torch

from ddz.cli import advisor
from ddz.env.public_tracker import PublicTableTracker
from ddz.env.rules import parse_cards_text as hand
from ddz.env.types import Action, ActionKind, Phase
from ddz.nn.model import Model, load_arch_config
from ddz.train.checkpoint import save_policy_only


def test_public_bottom_cannot_move_to_other_farmer_or_disappear():
    tracker = PublicTableTracker()
    tracker.start_classic_deal(hand('3345567890JQQKA2X'), 1)
    tracker.apply_auction(1, True)
    tracker.apply_auction(2, False)
    tracker.apply_auction(0, False)
    assert not tracker.legal_for_me()
    tracker.reveal_bottom(hand('D34'))
    with pytest.raises(ValueError, match='三家'):
        tracker.apply_doubles((False, True))
    tracker.apply_doubles((False, False, False))
    lead, = tracker.match_opponent_play(1, hand('3'))
    tracker.apply_play(1, lead)
    assert not tracker.match_opponent_play(2, hand('D'))
    assert tracker.match_opponent_play(2, hand('4'))
    tracker.apply_play(2, Action.simple(ActionKind.PASS))
    tracker.apply_play(0, Action.simple(ActionKind.PASS))
    # Last two cards of the landlord are lower-bounded by the unplayed bottom.
    tracker.hand_sizes[1] = 2
    assert not tracker.match_opponent_play(1, hand('55'))
    assert not tracker.match_opponent_play(1, hand('5'))
    assert tracker.match_opponent_play(1, hand('D'))


def test_live_bottom_and_auction_can_be_corrected(monkeypatch, capsys, tmp_path):
    torch.set_num_threads(1)
    keys = iter([
        '33333567890JQQKAX', '22kkkkjjj98888764', '0', '1',
        'wrong', '0', '0', 'undo', '0', '345', 'undo', '456',
        '100', 'undo', '0 1 0', 'exit',
    ])
    prompts = []
    def respond(prompt):
        prompts.append(prompt)
        return next(keys)
    monkeypatch.setattr('builtins.input', respond)
    path = tmp_path/'policy.pt'
    save_policy_only(path, Model(load_arch_config('small_v1')).export_policy(), 'classic_rob_v1', 1, 1)
    advisor.main(['--checkpoint', str(path), '--arch', 'small_v1',
                  '--device', 'cpu', '--search-profile', 'none'])
    assert not list(keys)
    display = capsys.readouterr().out
    assert '最多 4 张' in display and '无法识别叫抢结果' in display
    assert display.count('已撤回上一步') == 3
    assert len([p for p in prompts if '3 张公开底牌' in p]) == 3
    assert '4 | 5 | 6' in display and '加倍×2' in display


def test_live_doubles_and_declaration_reprompt(monkeypatch):
    assert advisor._parse_doubles('') == (False, False, False)
    for text in ('100', '1 0 0', 'y，n，n', 'y00'):
        assert advisor._parse_doubles(text) == (True, False, False)
    for text in ('1', '1011', '2 0 1', 'no', ',,,'):
        with pytest.raises(ValueError):
            advisor._parse_doubles(text)
    answers = iter(['-1', '2', 'bad', '1', '', 'exit'])
    monkeypatch.setattr('builtins.input', lambda _: next(answers))
    options = (Action.simple(ActionKind.CALL), Action.simple(ActionKind.ROB))
    assert advisor._declaration(options) == options[1]
    assert advisor._declaration(options) is None
    with pytest.raises(KeyboardInterrupt):
        advisor._declaration(options)


def test_gpu_search_options(monkeypatch):
    parsed = []
    monkeypatch.setattr(advisor, 'run_advisor', parsed.append)
    advisor.main([])
    advisor.main(['--screen', '--gpu-search'])
    plain, gpu = parsed
    assert (plain.checkpoint, plain.device, plain.search_profile) == ('recommended', 'cpu', 'none')
    assert (gpu.device, gpu.search_profile, gpu.watchdog, gpu.screen) == ('cuda', 'adaptive3', True, True)
    for conflict in (['--device', 'cpu'], ['--search-profile', 'none'], ['--no-watchdog']):
        with pytest.raises(SystemExit) as exc:
            advisor.main(['--gpu-search', *conflict])
        assert exc.value.code == 2


def test_recommended_closing_in_both_engines_and_gpu_fallback(monkeypatch, capsys):
    policy = Model(load_arch_config('unified_v1')).export_policy()
    policy.closing_mode = 'forced_v1'
    monkeypatch.setattr(advisor, 'load_policy_from_path', lambda *args: (policy, 'P6-5 8h'))
    started = []

    def worker(actor, profile, device, guard, *, closing_mode):
        started.append((actor, profile.profile_id, str(device), closing_mode))
        raise RuntimeError('worker failed')

    class Pure(advisor.SearchPolicy):
        def warmup(self):
            assert self.device.type == 'cpu' and self.profile.profile_id == 'none'
            assert self.closing_mode == 'forced_v1'
            super().warmup()

    monkeypatch.setattr(advisor, 'TimedSearch', worker)
    monkeypatch.setattr(advisor, 'SearchPolicy', Pure)
    for available in (False, True):
        monkeypatch.setattr(torch.cuda, 'is_available', lambda: available)
        advisor.main(['--screen', '--gpu-search', '--check-model'])
        out, err = capsys.readouterr()
        assert 'cpu' in out and '纯策略 FP32' in out and 'closing_mode=forced_v1' in out
        assert '降级' in err and ('worker failed' if available else 'CUDA 不可用') in err
    assert started == [(policy, 'adaptive3', 'cuda', 'forced_v1')]


def test_dead_search_worker_falls_back_to_cpu_policy(monkeypatch, capsys):
    """The first legal action is 不叫 / 不加倍 / the lowest single, never a recommendation."""
    policy = Model(load_arch_config('small_v1')).export_policy()
    monkeypatch.setattr(advisor, 'load_policy_from_path', lambda *args: (policy, 'test'))

    class Dead(advisor.TimedSearch):
        def __init__(self, actor, profile, *args, closing_mode='off', **kwargs):
            self.profile, self.closing_mode = profile, closing_mode
            self.error, self.process = 'Search process disconnected', None

    shown = []
    monkeypatch.setattr(advisor, 'TimedSearch', Dead)
    monkeypatch.setattr(advisor, '_print_advice',
                        lambda tracker, view, dec, **kwargs: shown.append((view, tracker.legal_for_me(), dec)))
    answers = iter(['XD2222AAAKKQQJJ34', '0', '1', '0', '0', '345', '000', 'exit'])
    monkeypatch.setattr('builtins.input', lambda _: next(answers))
    advisor.main(['--search-profile', 'adaptive3', '--device', 'cpu'])
    assert '已改用 CPU 纯策略' in capsys.readouterr().out
    assert [view.phase for view, _, _ in shown] == [Phase.CALL, Phase.DOUBLE, Phase.PLAY]
    plain = advisor.SearchPolicy(policy, advisor.load_search_profile('none'), device='cpu')
    for view, legal, decision in shown:
        expected = plain.analyze(view, legal)
        assert decision.mode == 'fallback_policy' and decision.action == expected.action
        assert decision.candidates == expected.candidates
