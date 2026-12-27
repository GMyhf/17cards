from dataclasses import replace
import json
from pathlib import Path

import pytest
import torch

from ddz.cli.bench_latency import public_positions
from ddz.cli.train_unified import (MixedCollector, ROTATION, PAIR_ROTATION, collect_stats,
                                   actor_rate, cosine_rate, drift, extension_source,
                                   initialize, schedule, shared_slots)
from ddz.eval import assets
from ddz.eval.douzero import DouZero
from ddz.env.env import Env
from ddz.env.types import NUM_RANKS, Phase
from ddz.nn.export import PolicyOnly
from ddz.nn.model import Model, load_arch_config
from ddz.nn.policy import PlayHead, StateTrunk
from ddz.obs.encoder import Encoder, expand_hist
from ddz.train.arena import load_policy, replay
from ddz.train.checkpoint import save_policy_only
from ddz.train.curriculum import TrainingPlan
from ddz.train.distill import extend_inputs
from ddz.obs.csr import segment_log_softmax
from ddz.train.learner import Learner, LearnerConfig, cold_penalty, _csr_indices


def mixed_batch():
    env = Env()
    env.reset(2026, 'classic_rob_v1')
    views, labels, actions = [], [], []
    turns = 0
    while turns < 3:
        choices = {}
        turns += env.phase == Phase.PLAY
        for seat in env.pending():
            views.append(env.observe(seat))
            labels.append(env.training_state(seat))
            legal = env.legal(seat)
            actions.append(legal)
            choices[seat] = legal[-1] if env.phase == Phase.CALL else legal[0]
        env.step(choices)
    enc = Encoder()
    return enc.actor(views), enc.actions(actions), enc.critic(labels)


@pytest.mark.parametrize('arch', ['unified_v1_small', 'unified_v1'])
def test_unified_shared_actor_and_export(arch, tmp_path):
    torch.manual_seed(2026)
    model = Model(load_arch_config(arch))
    obs, legal, private = mixed_batch()
    assert obs.public[:, :4].sum(0).min() > 0
    assert obs.public[-3:, 15:18].sum(0).tolist() == [1, 1, 1]
    assert obs.public[0, 15:18].sum() == 0
    assert all(p.requires_grad for p in model.parameters())
    h = model.encode(obs)
    logits = model.logits(h, obs, legal)
    belief = model.belief(h)
    log_probs, _ = model.value(h, private)
    assert logits.shape == (len(legal.rec),) and logits.dtype == torch.float32
    assert belief.shape == (len(obs.cards), 15, 3)
    (-log_probs[:, 0].mean()).backward()
    assert all(p.grad is None for p in model.trunk.parameters())
    (logits.square().mean() + belief.square().mean()).backward()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters())
    assert (model.trunk.role_affine.weight.grad.abs().sum(0) > 0).all()
    assert model.play_head.candidate[0].weight.grad[:, -NUM_RANKS:].abs().sum() > 0

    path = tmp_path / 'policy.pt'
    save_policy_only(path, model.export_policy(), 'classic_rob_v1', 0, 0)
    actor, _ = load_policy(path, torch.device('cpu'))
    assert type(actor) is PolicyOnly and not hasattr(actor, 'critic_head')
    assert model.count_parameters()['deploy'] == sum(p.numel() for p in actor.parameters())
    with torch.inference_mode():
        actual, beta = actor(obs, legal)
        torch.testing.assert_close(actual, logits)
        torch.testing.assert_close(beta, belief)
        # The search worker advances each observer from a cached prefix.
        history = actor.history
        state = history.init_state(len(obs.cards), obs.cards.device, torch.float32)
        features = expand_hist(obs.hist, obs.mask)
        for part in (slice(0, 2), slice(2, None)):
            state = history.advance(state, features[:, part], obs.mask[:, part])
        cached = actor.act_logits(obs, legal, hist_vec=history.summarize(state))
        torch.testing.assert_close(cached, actual)


def test_unified_is_opt_in():
    legacy = Model(load_arch_config('large_v1'))
    assert type(legacy.trunk) is StateTrunk and type(legacy.play_head) is PlayHead
    assert legacy.count_parameters()['total'] == 3_011_081
    with pytest.raises(ValueError, match='Unified'):
        Model(replace(legacy.cfg, arch_profile='unified_v1_small'))


def test_latency_positions_replay():
    cases = list(public_positions(Path(__file__).parent / 'fixtures/latency_classic_rob_v1.jsonl'))
    assert len(cases) == 144
    assert sum(len(legal) for _, legal in cases) == 1827
    assert {v.public[15:18].argmax() for v, _ in cases} == {0, 1, 2}


def test_ppo_start_requires_paired_critic(tmp_path):
    model = Model(load_arch_config('unified_v1'))
    path = tmp_path / 'policy.pt'
    save_policy_only(path, model.export_policy(), 'classic_rob_v1', 256, 100)
    data = dict(policy='wrong', critic=model.critic_head.state_dict())
    torch.save(data, tmp_path / 'critic.pt')
    with pytest.raises(ValueError, match='matching'):
        initialize(tmp_path)
    data['policy'] = assets.digest(path)
    torch.save(data, tmp_path / 'critic.pt')
    restored, origin, _ = initialize(tmp_path)
    assert all(p.requires_grad for p in restored.parameters())
    assert all(torch.equal(p, restored.state_dict()[k]) for k, p in model.state_dict().items())
    assert restored.history.event_proj.weight.data_ptr() != origin.history.event_proj.weight.data_ptr()


def test_ppo_rotation_and_seed_partition():
    seen = set()
    for generation, expected in enumerate(ROTATION, start=1):
        name, plan = schedule(generation, 24)
        assert name == expected
        assert [r.episode_id for r in plan] == list(range(24*(generation-1)+1, 24*generation+1))
        assert all(2**62 <= r.seed < 2**63 and r.seed not in seen for r in plan)
        seen.update(r.seed for r in plan)
        opponent_seats = torch.tensor([r.seat_policy for r in plan])
        assert opponent_seats.sum(0).tolist() == ([0]*3 if name == 'self' else [6]*3)
    assert len(seen) == len(ROTATION)*24


@pytest.mark.skipif(not (assets.ROOT / 'DouZero').is_dir(), reason='optional pinned DouZero')
def test_ppo_external_seats_are_not_learner_rows():
    dev = torch.device('cpu')
    teacher = DouZero('douzero-adp', dev)
    learner = Learner(Model(load_arch_config('unified_v1_small')),
                      LearnerConfig(ppo_epochs=1, minibatch_states=256, microbatch_max_states=256), dev)
    sampler = MixedCollector(2, 6, False, device=dev)
    name, plan = schedule(4, 12)
    assert name == 'douzero-adp'
    b, stats = sampler.games(learner.publish(), teacher, plan)
    assert 0 < b.num_rows < stats.total_decisions_all_seats
    by_id = {r.episode_id: r.seat_policy for r in plan}
    assert all(by_id[i][s] == 0 for i, s in zip(b.episode_ids.tolist(), b.seats.tolist()))
    audit = collect_stats(sampler.pool.episode_results(include_actions=False), True)
    assert audit['frozen_seats'] == 9
    assert learner.update(b).opt_steps > 0
    assert all(p.grad is not None for p in learner.model.parameters())


def test_balanced_rotation_and_warmup():
    for g, expected in enumerate(PAIR_ROTATION, 1):
        name, plan = schedule(g, 1152, paired=True)
        assert name == expected
        seats = torch.tensor([r.seat_policy for r in plan])
        assert seats.sum(0).tolist() == [384] * 3
        n = seats.sum(1)
        assert n.bincount().tolist() == [384] * 3
        shared = shared_slots(torch.arange(1152))
        assert not shared[n == 0].any()
        for mask in (shared, ~shared):
            for k in (1, 2):
                assert seats[mask & (n == k)].sum(0).tolist() == [64*k] * 3
        seeds = {r.seed for r in plan}
        assert seeds.isdisjoint(r.seed for r in schedule(g, 1152)[1])
        assert seeds.isdisjoint(r.seed for r in schedule(g, 1152, paired=True, smoke=True)[1])
    assert actor_rate(1, 0., 0., 2.5e-5, 1.e-5) == 0.
    assert actor_rate(100, 180., 0., 2.5e-5, 1.e-5) == pytest.approx(2.5e-5)
    assert actor_rate(101, 1800., 180., 2.5e-5, 1.e-5) < 2.5e-5
    assert actor_rate(2000, 3600., 180., 2.5e-5, 1.e-5) == pytest.approx(1.e-5)


def test_extension_keeps_original_protocol_and_time_origin(tmp_path):
    for name in ('metrics.jsonl', 'policy.pt', 'resume.pt'):
        (tmp_path / name).write_bytes(name.encode())
    protocol = dict(code='old', value_generations=156, sources={'start': 'cold'},
                    training_code=['learner'], cfg={'beta_play': .04})
    (tmp_path / 'plan.json').write_text(json.dumps(protocol))
    summary = dict(generations=1997, seconds=3600.3, warm_generations=156,
                   metrics=assets.digest(tmp_path/'metrics.jsonl'),
                   policy={'sha256': assets.digest(tmp_path/'policy.pt')})
    (tmp_path / 'summary.json').write_text(json.dumps(summary))
    source = extension_source(tmp_path, dict(protocol, code='new'))
    begin = source['seconds']
    rates = [cosine_rate(begin + t, begin, begin + 10800, 2.e-5, 8.e-6)
             for t in (0, 5400, 10800, 10801)]
    assert rates == pytest.approx([2.e-5, 1.4e-5, 8.e-6, 8.e-6])
    assert schedule(source['generation'] + 1, 1152, paired=True)[1][0].episode_id == 2300545
    for diff in (dict(sources={'start': 'wrong'}), dict(training_code=['changed']), dict(cfg={})):
        with pytest.raises(ValueError, match='protocol'):
            extension_source(tmp_path, dict(protocol, **diff))
    (tmp_path / 'metrics.jsonl').write_text('corrupt')
    with pytest.raises(ValueError, match='endpoint'):
        extension_source(tmp_path, protocol)


def test_cold_reference_cache_and_kl_direction():
    obs, legal, _ = mixed_batch()
    learner = Learner(Model(load_arch_config('unified_v1_small')),
                      LearnerConfig(microbatch_max_states=2, microbatch_max_actions=4), torch.device('cpu'))
    ref = learner.publish().eval().requires_grad_(False)
    off = legal.offsets
    cached = learner.reference_log_probs(ref, obs, legal.rec, off, off.numpy(), obs.mask.sum(1).numpy())
    expected = segment_log_softmax(ref.act_logits(obs, legal), off)
    torch.testing.assert_close(cached, expected)
    order = torch.arange(len(off)-2, -1, -1)
    idx, _, _ = _csr_indices(off.long(), order, len(cached))
    torch.testing.assert_close(cached[idx], torch.cat(expected.split(off.diff().tolist())[::-1]))

    logits = torch.tensor([.2, 2., -1., 1., -3.], requires_grad=True)
    ref_lp = torch.tensor([.7, .1, .2, .8, .2]).log().requires_grad_()
    lp = torch.cat([x.log_softmax(0) for x in logits.split([3, 2])])
    owner = torch.tensor([0, 0, 0, 1, 1])
    play = torch.tensor([True, False])
    loss, totals = cold_penalty(lp, ref_lp, owner, play, torch.zeros(2), .04, .09)
    control = sum(b * torch.nn.functional.kl_div(q.detach(), p, reduction='sum', log_target=True)
                  for b, q, p in zip((.04, .09), ref_lp.split([3, 2]), lp.split([3, 2]))) / 2
    torch.testing.assert_close(loss, control)
    torch.testing.assert_close(torch.autograd.grad(loss, logits, retain_graph=True)[0],
                               torch.autograd.grad(control, logits, retain_graph=True)[0])
    assert totals[0].tolist() == [1., 1.]
    loss.backward()
    assert ref_lp.grad is None
    assert cold_penalty(lp, lp, owner, play, torch.zeros(2), .04, .09)[0].item() == 0.


@pytest.mark.skipif(not (assets.ROOT / 'DouZero').is_dir(), reason='optional pinned DouZero')
def test_paired_ppo_updates_partner_head_and_all_actor_modules():
    dev = torch.device('cpu')
    model = extend_inputs(Model(load_arch_config('unified_v1_small')))
    before = {k: v.clone() for k, v in model.state_dict().items()}
    cfg = LearnerConfig(ppo_epochs=1, minibatch_states=512, microbatch_max_states=512,
                        entropy_coef=.004, partner_loss_coef=.02, beta_play=.04, beta_bid=.09)
    learner = Learner(model, cfg, device=dev)
    learner.configure_plan(TrainingPlan(0, .000025, .00001, 1800, .015, 6., mask_value=True))
    sampler = MixedCollector(2, 18, False, device=dev)
    name, plan = schedule(3, 36, paired=True)
    ref = learner.publish().eval().requires_grad_(False)
    batch, stats = sampler.games(ref, DouZero(name, dev), plan, balanced=True)
    episodes = sampler.pool.episode_results()
    exposure = collect_stats(episodes, True, paired=True)
    assert exposure['frozen_seats'] == 36
    assert exposure['solo'] == exposure['shared'] == exposure['two'] == 12
    assert batch.num_rows < stats.num_rows
    fixed = shared_slots(batch.episode_ids - plan[0].episode_id)
    assert batch.public[fixed, 3].all() and not batch.public[~fixed, 3].all()
    for row in episodes:
        if shared_slots(row['episode_id'] - 1):
            replay(row, fixed_bidders=range(3))
    assert learner.warm_value(batch, .0001)[0] > 0
    distances = drift(model, before)
    assert distances.pop('critic_head') > 0 and not any(distances.values())
    result = learner.update(batch, generation=1, learning_rate=.000025, reference=ref)
    assert result.opt_steps > 0 and result.reference_stats['entropy_bid'] > 0
    assert learner.optimizer.param_groups[0]['lr'] == pytest.approx(.000025)
    assert all(x > 0 for x in drift(model, before).values())
    assert not hasattr(learner.publish(), 'partner_head')
