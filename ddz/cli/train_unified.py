"""Full-network PPO from a P6 policy/critic pair against real, frozen opponents."""
from __future__ import annotations

import argparse
from collections import Counter, deque
from contextlib import ExitStack
from dataclasses import asdict, replace
from hashlib import sha256
import json
import math
from pathlib import Path
import shutil
import signal
import struct
import time

import torch
import yaml

from ddz import _ddz_cpp
from ddz.env.rules import load_rule_spec
from ddz.eval.assets import digest
from ddz.eval.public import fixed_bid
from ddz.train import arena
from ddz.train.checkpoint import load_checkpoint, save_checkpoint, save_policy_only
from ddz.train.champion import atomic_json
from ddz.train.collector import Collector
from ddz.train.curriculum import TrainingPlan
from ddz.train.distill import OPPONENTS, RULE, initialize, opponent
from ddz.train.league import deal_seed
from ddz.train.learner import Learner, LearnerConfig
from ddz.train.seed_registry import reserve_range, validate_disjoint


# One opponent per mixed generation amortizes inference over many tables.
# Each 12-generation cycle has four pure generations and eight half-mixed ones.
ROTATION = ('self', 'perfectdou', 'self', 'douzero-adp', 'p5-139533', 'p6-1',
            'self', 'perfectdou', 'self', 'douzero-wp', 'p5-157241', 'p5-3')
OFFSET = 1 << 59
PAIR_ROTATION = ('perfectdou', 'p5-3', 'douzero-adp', 'p5-157241', 'douzero-wp', 'p5-139533')
PAIR_OFFSET = OFFSET + (2 << 56)
SMOKE_OFFSET = OFFSET + (3 << 56)
WARMUP = 100
VALUE_LR = 1.e-4
A_ROTATION = ('perfectdou', 'p5-3', 'douzero-adp', 'douzero-wp', 'perfectdou', 'p5-157241',
              'p5-3', 'douzero-adp', 'perfectdou', 'douzero-wp', 'p5-3', 'p5-139533')
# Only the verified four-hour endpoint is eligible for this continuation.
PARENT_FILES = {
    'plan.json': 'd62e1bc2f19b9788ea750af3a37876a641e01d8cb89571c82527d48326630aa6',
    'summary.json': '19eeffb06f92b414327dbd190bb1e09c574e1e3505da679e89904c7332a70d75',
    'metrics.jsonl': '33e594a3759d73141d1b269e5c5fc38090c0c39b318b33d3a637acaecaa19659',
    'policy.pt': '3e8e23d1dc44709fc4242feb9563c24e80f1f4c96dc912524b6aaa2aa27b9d49',
    'resume.pt': 'bb9270dd3c3f19a3b445efaea46837afa32c4dc92bdd4d7a0dfd0c1bae844be4',
}
ITERATIVE = 'p6-5-iter'
H8_PLAN = 'fc903d8e2ca29d80096d65d6f6cd62ef155cfbf8c3e66748aef5916440bf4e48'
H8_GATE = '08a0607728f7d4fff2083edef56e2a16207a9b10443b5551ff0edf9924934a6f'
H8_LEARNER = 'ca2eb523b7c1b8b2deca9908ace8a6b7f8dfafa5b53c9a4642a193c2accee681'
HOLDOUT = '50b76d85e3cbfe30ac0ab2157ed827bcdee7d864adbb1134dcdb45d7b61bcb5d'


def schedule(generation, tables, *, paired=False, smoke=False, after=None):
    """Assign seats and bid protocols before dealing. Each group of 18
    includes all three focal seats in each mixed lineup and bid protocol."""
    if generation < 1 or tables <= 0 or tables % (18 if paired else 12):
        raise ValueError('Invalid generation or incomplete lineup cycle')
    start = (generation - 1) * tables
    if start + tables > 1 << 56:
        raise ValueError('Exhausted P6 PPO training seeds')
    rotation, offset = (PAIR_ROTATION, PAIR_OFFSET) if paired else (ROTATION, OFFSET)
    if smoke:
        offset = SMOKE_OFFSET
    name = rotation[(generation - 1) % len(rotation)]
    if after is not None:
        if not paired or smoke or generation <= after:
            raise ValueError('Invalid continuation boundary')
        name = A_ROTATION[(generation-after-1) % len(A_ROTATION)]
    plan = []
    for i in range(tables):
        seats = [0, 0, 0]
        if paired:
            if i % 3:
                focal = i // 6 % 3
                seats = [int((s == focal) == (i % 3 == 1)) for s in range(3)]
        elif name != 'self' and i < tables // 2:
            seats = [int((s == i % 3) == bool(i % 2)) for s in range(3)]
        plan.append(_ddz_cpp.EpisodeSpec(start+i+1, deal_seed(4242, offset+start+i), RULE, seats))
    return name, plan


def shared_slots(indices):
    return (indices % 6 == 1) | (indices % 6 == 2)


def exclude_fixed_bids(batch, first_episode):
    """Remove controller choices before computing advantages or PPO ratios."""
    fixed = shared_slots(batch.episode_ids - first_episode) & (batch.public[:, 3] == 0)
    rows = (~fixed).nonzero().flatten()
    sizes = batch.offsets.diff()[rows].long()
    off = torch.cat((sizes.new_zeros(1), sizes.cumsum(0)))
    idx = torch.arange(off[-1]) + (batch.offsets[rows] - off[:-1]).repeat_interleave(sizes)
    fields = {key: getattr(batch, key)[rows] for key in (
        'cards', 'public', 'hist', 'mask', 'private', 'belief_targets', 'picks',
        'old_logp', 'targets', 'seats', 'episode_ids', 'redeal_idxs')}
    return replace(batch, **fields, offsets=off.int(), legal_rec=batch.legal_rec[idx])


class MixedCollector(Collector):
    """Keep the on-policy sampler intact. PID 1 uses the public arena adapter."""

    balanced = False

    @torch.inference_mode()
    def _infer_policy_batch_gpu(self, policy, pid, b):
        if pid == 0:
            picks, lp = super()._infer_policy_batch_gpu(policy, pid, b)
        else:
            if self.incremental_gru or pid != 1:
                raise ValueError('Arena opponents require full public history')
            choices = arena.greedy(policy, b, self.device, bf16=False, shared_bid=False)
            picks = torch.from_numpy(choices).to(self.device)
            lp = torch.zeros(len(picks), device=self.device)
        if self.balanced:
            override = shared_slots(b['slot_ids']) & (b['public'][:, 3] == 0)
            if override.any():
                fixed = torch.as_tensor(fixed_bid(b), device=self.device, dtype=picks.dtype)
                picks = torch.where(torch.as_tensor(override, device=self.device), fixed, picks)
        return picks, lp

    def games(self, current, other, plan, *, balanced=False):
        self.balanced = balanced
        if balanced and (len(plan) > self._slots or other is None or
                         any(p.episode_id != plan[0].episode_id + i for i, p in enumerate(plan))):
            raise ValueError('Shared bidding requires one ordered episode per slot')
        self.incremental_gru = other is None
        policies = {0: current}
        if other is not None:
            policies[1] = other
        batch, stats = self.collect(plan, policies, full_history=True)
        if stats.num_episodes != len(plan) or stats.num_liveness_faults:
            raise RuntimeError('Incomplete generation')
        if balanced:
            batch = exclude_fixed_bids(batch, plan[0].episode_id)
        return batch, stats


def load_opponents(stack, args, origin, identity, device, *, paired=False):
    players = {'self': None}
    sources = {'start': identity}
    if not paired:
        players['p6-1'] = origin.to(device).eval().requires_grad_(False)
    for name, path in [('p5-3', args.p53), ('p5-139533', args.champ139533), ('p5-157241', args.champ157241)]:
        agent, meta = arena.load_policy(path, device)
        if meta['trained_rule'] != RULE:
            raise ValueError(f'Wrong rules for {name}')
        players[name] = agent.requires_grad_(False)
        sources[name] = meta
    for name in OPPONENTS:
        agent = stack.enter_context(opponent(name, device))
        players[name] = agent
        sources[name] = agent.meta
    return players, sources


def collect_stats(episodes, mixed, *, paired=False):
    """Audit the actual lineups and count current-player farmer partnerships."""
    frozen = pairs = solo = landlords = two = shared = 0
    for row in episodes:
        seats = row['seat_policy']
        n = sum(seats)
        frozen += n
        pairs += n == 1 and seats[row['landlord']] == 1
        solo += n == 2
        two += n == 1
        landlords += n == 2 and seats[row['landlord']] == 0
        if paired:
            shared += int(shared_slots(row['episode_id'] - 1))
    expected = (3 * len(episodes) // 4, len(episodes) // 4) if mixed else (0, 0)
    if paired:
        expected = (len(episodes), len(episodes) // 3)
        if two != len(episodes) // 3 or shared != two:
            raise RuntimeError('Unbalanced auction or lineup cycle')
    if (frozen, solo) != expected:
        raise RuntimeError('Unexpected opponent exposure')
    return dict(frozen_seats=frozen, current_farmer_pairs=pairs, current_solo_landlords=landlords,
                solo=solo, two=two, self_play=len(episodes)-solo-two, shared=shared)


def actor_rate(step, seconds, warm_end, peak, final, smoke=False):
    """Linear warmup, then time-based cosine decay. Smoke tests hold the peak."""
    if step <= WARMUP:
        return peak * (step - 1) / (WARMUP - 1)
    if smoke:
        return peak
    return cosine_rate(seconds, warm_end, 3600., peak, final)


def cosine_rate(seconds, start, end, peak, final):
    """The time origin is fixed at the phase boundary, including across resumes."""
    progress = min(1., max(0., (seconds - start) / (end - start)))
    return final + (peak - final) * .5 * (1 + math.cos(math.pi * progress))


def continuation_rate(t, *, iterative=False):
    if t < 0:
        raise ValueError('Invalid continuation clock')
    if iterative:
        if t < 300:
            return 7.e-6 + 6.e-6 * t / 300
        return cosine_rate(t, 300, 14400, 1.3e-5, 5.e-6)
    if t < 300:
        return 8.e-6 + 8.e-6 * t / 300
    return cosine_rate(t, 300, 14400, 1.6e-5, 7.e-6)


def extension_source(folder, protocol):
    """Validate the one-hour run against the original settings before changing them."""
    previous = json.loads((folder / 'plan.json').read_text())
    expected = json.loads(json.dumps(protocol))
    # The v2 entry point changes. Keep engine, model/learner code, frozen opponents,
    # cold policy and critic, seeds, seat rotation and original hyperparameters exact.
    expected['code'] = previous['code']
    if previous != expected:
        raise ValueError('Incompatible one-hour training protocol')
    summary = json.loads((folder / 'summary.json').read_text())
    if (not 3600 <= summary['seconds'] < 3660 or summary['warm_generations'] != protocol['value_generations']
            or summary['metrics'] != digest(folder / 'metrics.jsonl')
            or summary['policy']['sha256'] != digest(folder / 'policy.pt')):
        raise ValueError('Expected an intact one-hour endpoint')
    return dict(generation=summary['generations'], seconds=summary['seconds'], code=previous['code'],
                plan=digest(folder / 'plan.json'), checkpoint=digest(folder / 'resume.pt'),
                metrics=summary['metrics'], policy=summary['policy']['sha256'])


@torch.no_grad()
def drift(model, initial):
    """Relative Frobenius distance of each module, including training-only heads."""
    output = {}
    for name, module in model.named_children():
        square = delta = 0.
        for key, param in module.named_parameters():
            old = initial[name + '.' + key]
            square += old.square().sum().item()
            delta += (param.cpu() - old).square().sum().item()
        output[name] = math.sqrt(delta / square)
    return output


def read_parent(folder, protocol):
    for name, expected in PARENT_FILES.items():
        if digest(folder / name) != expected:
            raise ValueError(f'Wrong P6-4 endpoint digest: {name}')
    parent = json.loads((folder / 'plan.json').read_text())
    summary = json.loads((folder / 'summary.json').read_text())
    # Compare all effective runtime inputs against the pinned, final v2 plan.
    expected = json.loads(json.dumps(protocol))
    expected['training_code'][-1] = H8_LEARNER
    expected['cfg'].update(lr=2.e-5, beta_play=.025)
    expected['plan'].update(start=parent['parent']['generation'], lr=2.e-5, lr_final=8.e-6, decay_gens=5500)
    for key in ('code', 'rate_schedule'):
        expected[key] = parent[key]
    for key, value in expected.items():
        if value != parent[key]:
            raise ValueError(f'Incompatible four-hour protocol: {key}')
    if (parent['version'] != 'p6-4-v2' or summary['generations'] != 7471
            or summary['episodes'] != 8606592 or summary['metrics'] != PARENT_FILES['metrics.jsonl']
            or summary['policy']['sha256'] != PARENT_FILES['policy.pt']):
        raise ValueError('Invalid P6-4 summary')
    return dict(path=str(folder), files=PARENT_FILES, version=parent['version'], code=parent['code'],
                generation=summary['generations'], seconds=summary['seconds'])


def read_eight_hours(folder, protocol):
    """Pin the approved h8 commit via the signed-off gate, including its exact exports."""
    path, commit = committed(folder)
    if (path.name != 'h8' or commit['plan'] != H8_PLAN or digest(path/'gate.json') != H8_GATE
            or commit['generation'] != 13864 or commit['metrics'] != digest(folder/'metrics.jsonl')):
        raise ValueError('Wrong P6-5 eight-hour endpoint')
    check_release(folder, 'h8')
    plan = json.loads((folder/'plan.json').read_text())
    # The only permitted implementation changes are the CLI and the split-reference learner.
    expected = json.loads(json.dumps(protocol))
    expected['training_code'][-1] = H8_LEARNER
    expected['cfg'].update(lr=1.6e-5, beta_play=.018)
    expected['plan'].update(start=plan['parent']['generation'], lr=1.6e-5, lr_final=7.e-6, decay_gens=6400)
    expected.update(schedule=list(A_ROTATION), actor_warmup=0, rate_schedule=plan['rate_schedule'],
                    code=plan['code'])
    for key, value in expected.items():
        if value != plan[key]:
            raise ValueError(f'Incompatible eight-hour protocol: {key}')
    if commit['seeds']['stop'] != PAIR_OFFSET + commit['generation'] * plan['tables']:
        raise ValueError('Wrong continuation deal boundary')
    return dict(path=str(folder), snapshot='h8', generation=commit['generation'], seconds=commit['seconds'],
                version=plan['version'], code=plan['code'], training_code=plan['training_code'],
                rotation_origin=plan['parent']['generation'], gate=H8_GATE,
                files={'plan.json': H8_PLAN, 'metrics.jsonl': commit['metrics'],
                       'policy.pt': commit['policy.pt'], 'resume.pt': commit['resume.pt']})


def check_restored(learner, saved, plan, policy_path):
    """Compare the export on CPU without consuming the restored RNG streams."""
    export = torch.load(policy_path, map_location='cpu', weights_only=True)
    params = list(learner.model.parameters())
    states = learner.optimizer.state
    weights = learner.model.export_policy().state_dict()
    if (saved['training_plan'] != plan['plan'] or saved['episodes_per_gen'] != plan['tables']
            or export['generation'] != saved['generation'] or export['total_rows'] != saved['total_rows']
            or export['model'].keys() != weights.keys() or (learner.device.type == 'cuda' and saved['cuda_rng'] is None)
            or len(states) != len(params) or not math.isfinite(learner.adv_rms)
            or any(not torch.equal(t.cpu(), export['model'][key]) for key, t in weights.items())):
        raise ValueError('Incomplete optimizer, training plan or policy snapshot')
    for param in params:
        state = states.get(param, {})
        if ('step' not in state or not torch.isfinite(param).all() or
                any(k not in state or state[k].shape != param.shape or not torch.isfinite(state[k]).all()
                    for k in ('exp_avg', 'exp_avg_sq'))):
            raise ValueError('Missing or invalid AdamW state')


def restore_log(path, length, expected, generation, seconds, total_rows, *, truncate):
    with path.open('r+b' if truncate else 'rb') as f:
        prefix = f.read(length)
        if len(prefix) != length or sha256(prefix).hexdigest() != expected:
            raise ValueError('Incomplete or corrupt committed training log')
        lines = prefix.splitlines()
        tail = json.loads(lines[-1])
        if (len(lines) != generation or tail['generation'] != generation or tail['seconds'] != seconds
                or tail['total_rows'] != total_rows):
            raise ValueError('Invalid generation at log boundary')
        if truncate:
            f.truncate(length)
        elif f.read(1):
            raise ValueError('Unexpected tail in parent log')
    return [json.loads(line) for line in lines[-600:]]


def committed(folder):
    manifest = json.loads((folder / 'latest.json').read_text())
    path = folder / manifest['snapshot']
    if path.parent != folder or path.is_symlink() or manifest['snapshot'] not in (
            'h6', 'h8', 'h10', 'h12', 'roll0', 'roll1'):
        raise ValueError('Invalid checkpoint location')
    if (manifest != json.loads((path / 'commit.json').read_text()) or
            any(digest(path / k) != manifest[k] for k in ('resume.pt', 'policy.pt'))
            or digest(folder / 'plan.json') != manifest['plan']):
        raise ValueError('Damaged committed snapshot')
    return path, manifest


def check_release(folder, tag='h6'):
    milestone = folder / tag
    gate = json.loads((milestone / 'gate.json').read_text())
    paired = folder.parent/tag/'paired-shared.json'
    if (gate['pass'] is not True or not gate['checks'] or not all(gate['checks'].values()) or
            gate['commit'] != digest(milestone / 'commit.json') or
            gate['audit'] != digest(milestone / 'audit.json') or
            gate['paired'] != digest(paired)):
        raise ValueError(f'{tag} gate has not passed')
    if tag == 'h10':
        checks, _ = iterative_gate(milestone, paired)
        if checks != gate['checks'] or not all(checks.values()):
            raise ValueError('Ten-hour gate evidence mismatch')


def check_deals(episodes, plan):
    expected = {p.episode_id: p for p in plan}
    counts = Counter()
    for row in episodes:
        spec = expected.pop(row['episode_id'])
        seats = row['seat_policy']
        if (spec.seed != row['seed'] or list(spec.seat_policy) != list(seats)
                or row['liveness_fault'] or sum(row['reward']) != 0):
            raise RuntimeError('Deal, lineup or settlement mismatch')
        shared = shared_slots(row['episode_id']-1)
        if shared and sum(seats) == 1 and seats[row['landlord']] == 1:
            counts['pairs'] += 1
        if shared and sum(seats) == 2 and seats[row['landlord']] == 0:
            counts['landlords'] += 1
    if expected:
        raise RuntimeError('Missing PPO deals')
    return dict(shared_pairs=counts['pairs'], shared_landlords=counts['landlords'])


def window_report(rows):
    window = list(rows)[-120:]
    splits = {}
    for r in window:
        counter = splits.setdefault(r['opponent'], Counter())
        for key in ('rows', 'duration', 'current_farmer_pairs', 'current_solo_landlords',
                    'shared_pairs', 'shared_landlords'):
            counter[key] += r[key]
        counter['generations'] += 1
    return dict(splits=splits, rows_per_hour=3600*sum(r['rows'] for r in window)/sum(r['duration'] for r in window),
                fuse_rate=sum(r['kl_stop'] for r in rows)/len(rows),
                fraction=sum(r['updated'] for r in rows)/(2*sum(r['rows'] for r in rows)))


def rolling_stop(rows):
    """The iterative stage checks every generation, including across both boundaries."""
    return len(rows) == 600 and (sum(r['kl_stop'] for r in rows) > 18 or
            sum(r['updated'] for r in rows) < .98 * 2 * sum(r['rows'] for r in rows))


def regression_alerts(stats):
    limits = {'equal': -.015, 'pd': -.030, 'pd_pair': -.040, 'pd_win': -.7,
              'pd_solo': -.09, 'wp_solo': -.09}
    alarms = [k for k, cutoff in limits.items() if stats[k]['mean'] < cutoff]
    stop = len(alarms) >= 2 or any(stats[k]['ci95'][1] < 0 for k in alarms)
    return alarms, stop


def iterative_gate(milestone, paired):
    """Recompute from pinned inputs on resume. A pass flag alone cannot release h10."""
    def read(path):
        return json.loads(path.read_text())

    commit, audit = read(milestone/'commit.json'), read(milestone/'audit.json')
    data, plan = read(paired), read(milestone.parent/'plan.json')
    refs = {'candidate': commit['policy.pt'], 'h8': plan['play_reference']['sha256'],
            'h4': PARENT_FILES['policy.pt']}
    if (data['mode'] != 'shared' or data['n'] != (4096 if milestone.name == 'h10' else 8192)
            or audit['policy'] != commit['policy.pt'] or audit['states'] != HOLDOUT
            or any(data['inputs'][opp+'/'+tag]['sha256'] != sha
                   for opp in OPPONENTS for tag, sha in refs.items())):
        raise ValueError('Invalid gate sample or snapshot')
    keys = {'equal': ('equal', 'score'), 'pd': ('perfectdou', 'score'),
            'pd_pair': ('perfectdou', 'pair'), 'pd_win': ('perfectdou', 'pair_win'),
            'pd_solo': ('perfectdou', 'landlord'), 'wp_solo': ('douzero-wp', 'landlord')}
    stats = {k: data['stats'][f'{o}/vs_h8/{metric}'] for k, (o, metric) in keys.items()}
    alarms, stop = regression_alerts(stats)
    checks = dict(regression=not stop, cold_play=audit['play']['cold_to_current'] <= .14,
                  ref_play=audit['play']['h8_to_current'] <= .06,
                  flips=audit['play']['cold_vs_current_flips'] <= .11,
                  bid_entropy=audit['bid']['current_entropy'] >= .110,
                  partner=audit['action']['current_accuracy'] >= .75)
    history = deque(maxlen=600)
    log = (milestone.parent/'metrics.jsonl').read_bytes()[:commit['log_bytes']]
    if sha256(log).hexdigest() != commit['metrics']:
        raise ValueError('Unverified generation log')
    start = plan['parent']['generation']
    checks.update(rolling=True, peak=True)
    for line in log.splitlines()[start-600:]:
        r = json.loads(line)
        history.append(r)
        if r['generation'] > start:
            checks['rolling'] &= not rolling_stop(history)
            checks['peak'] &= r['peak_gib'] <= 12
    return checks, dict(stats, alarms=alarms)


def run(args, stack):
    iterative = args.protocol == ITERATIVE
    continuation = iterative or args.protocol == 'p6-5-a'
    pause, target = (10, 12) if iterative else (6, 8)
    play_reference = None
    folder = args.out
    if continuation:
        if (args.smoke or args.extend_from or args.hours != 1 or
                any(x is not None for x in (args.lr, args.final_lr, args.decay))):
            raise ValueError('P6-5 A uses fixed continuation settings')
        if args.resume:
            frozen = json.loads((folder / 'plan.json').read_text())
            if args.parent_run or frozen.get('version') != args.protocol:
                raise ValueError('Resume the P6-5 child without overriding its parent')
            args.parent_run = Path(frozen['parent']['path'])
        elif not args.parent_run or args.target_hours != target or args.pause_at_hours != pause or folder.exists():
            raise ValueError(f'Expected fresh {target}h child with mandatory pause at {pause}h')
        if folder.resolve().is_relative_to(args.parent_run.resolve()):
            raise ValueError('Cannot resume in the parent directory')
    elif args.parent_run or args.target_hours or args.pause_at_hours:
        raise ValueError('P6-5 options require --protocol p6-5-a')
    device = torch.device('cuda')
    torch.set_num_threads(1)
    torch.manual_seed(6201)
    torch.cuda.set_per_process_memory_fraction(min(.72, torch.cuda.get_per_process_memory_fraction()))
    hw = yaml.safe_load(args.config.read_text(encoding='utf-8'))
    rule = load_rule_spec(RULE)
    model, origin, identity = initialize(args.start)
    paired = hasattr(model, 'partner_head')
    if continuation and not paired:
        raise ValueError('P6-5 requires the paired P6-3 reference')
    if args.smoke and (not paired or args.resume):
        raise ValueError('Smoke requires a fresh cold start with training heads')
    extending = args.extend_from is not None
    if extending and (not paired or args.smoke or args.hours != 4 or
                      any(x is not None for x in (args.lr, args.final_lr, args.decay))):
        raise ValueError('Use --extend-from with --hours 4 and the P6-4 continuation settings')
    if paired and args.hours > 1 and not extending:
        raise ValueError('The P6-4 evaluation gate is limited to one hour')
    warm_generations = (12 if args.smoke else 156) if paired else 0
    rotation = PAIR_ROTATION if paired else ROTATION
    lr = args.lr if args.lr is not None else (2.5e-5 if paired else 2.e-5)
    final_lr = args.final_lr if args.final_lr is not None else (1.e-5 if paired else 5.e-6)
    decay = args.decay if args.decay is not None else (1800 if paired else 8500)
    initial = {k: v.clone() for k, v in model.state_dict().items()} if paired else None
    cfg = LearnerConfig(
        score_scale=rule.score_scale, entropy_coef=.004 if paired else rule.entropy_coef, lr=lr, kl_stop=.015,
        partner_loss_coef=.02 if paired else 0.,
        beta_play=.04 if paired else 0., beta_bid=.09 if paired else 0.,
        **{k: hw[k] for k in ('ppo_epochs', 'minibatch_states', 'microbatch_max_states',
                              'microbatch_max_actions', 'weight_decay', 'grad_clip_norm', 'clip_eps',
                              'adv_rms_ema', 'adv_clip', 'value_loss_coef', 'belief_loss_coef')})
    learner = Learner(model, cfg, device, seed=6201)
    training = TrainingPlan(0, lr, final_lr, decay, cfg.kl_stop, cfg.adv_clip, mask_value=True)
    learner.configure_plan(training)
    collector = MixedCollector(num_threads=hw['num_threads'], envs_per_thread=hw['envs_per_thread'],
                               pin_cores=hw['pin_ccd0'], device=device, seed=6202)
    torch.set_float32_matmul_precision('highest')
    players, sources = load_opponents(stack, args, origin, identity, device, paired=paired)
    reference = origin.to(device).eval().requires_grad_(False) if paired else None
    tables = int(hw['episodes_per_gen_init'])
    protocol = dict(rule=asdict(rule), cfg=asdict(cfg), plan=asdict(training), schedule=rotation,
                    tables=tables, offset=PAIR_OFFSET if paired else OFFSET, hardware=hw, parameters=model.count_parameters(),
                    sources=sources, critic=digest(args.start / 'critic.pt'), torch=str(torch.__version__),
                    engine=digest(Path(_ddz_cpp.__file__)), code=digest(Path(__file__)))
    if paired:
        from ddz.nn import partner, unified
        from ddz.train import learner as learner_module
        protocol.update(offset=SMOKE_OFFSET if args.smoke else PAIR_OFFSET, smoke=args.smoke,
                        value_lr=VALUE_LR, value_generations=warm_generations, actor_warmup=WARMUP,
                        rate_schedule='linear warmup then 3600s cosine; smoke holds peak',
                        self_tables=tables//3, solo_tables=tables//3, two_tables=tables//3,
                        shared_bid_tables=tables//3,
                        training_code=[digest(Path(m.__file__)) for m in (partner, unified, learner_module)])
    budget = 300. if args.smoke else args.hours * 3600
    if continuation:
        parent = (read_eight_hours if iterative else read_parent)(args.parent_run, protocol)
        rotation = A_ROTATION
        cfg.lr, cfg.beta_play = (1.3e-5, .025) if iterative else (1.6e-5, .018)
        training = replace(training, start=parent['generation'], lr=cfg.lr,
                           lr_final=5.e-6 if iterative else 7.e-6, decay_gens=6400)
        budget = parent['seconds'] + 14400
        protocol.update(version=args.protocol, parent=parent, cfg=asdict(cfg), plan=asdict(training),
                        schedule=rotation, rate_schedule='8e-6 to 1.6e-5 over 300s then 14100s cosine to 7e-6',
                        budget_seconds=budget, pause_seconds=parent['seconds']+7200,
                        seed_start=PAIR_OFFSET+tables*parent['generation'], actor_warmup=0,
                        dependencies={f: digest(Path(f)) for f in (
                            'ddz/train/arena.py', 'ddz/train/seed_registry.py', 'ddz/train/checkpoint.py',
                            'ddz/train/league.py', 'ddz/train/collector.py', 'ddz/train/distill.py',
                            'ddz/nn/model.py', 'ddz/nn/export.py', 'ddz/eval/public.py',
                            'ddz/eval/perfect.py', 'ddz/eval/douzero.py')})
        if iterative:
            base_plan = json.loads((args.parent_run/'plan.json').read_text())
            if protocol['dependencies'] != base_plan['dependencies']:
                raise ValueError('Eight-hour training dependencies changed')
            play_reference, info = arena.load_policy(args.parent_run/'h8/policy.pt', device,
                                                     expected_sha256=parent['files']['policy.pt'])
            play_reference.eval().requires_grad_(False)
            protocol.update(play_reference=info, bid_reference=identity['sha256'], closing_mode='off',
                            holdout=HOLDOUT, rate_schedule='7e-6 to 1.3e-5 over 300s then 14100s cosine to 5e-6')
    elif extending:
        parent = extension_source(args.extend_from, protocol)
        budget = parent['seconds'] + 3 * 3600
        lr, final_lr = 2.e-5, 8.e-6
        cfg.lr, cfg.beta_play = lr, .025
        training = replace(training, start=parent['generation'], lr=lr, lr_final=final_lr, decay_gens=5500)
        protocol.update(version='p6-4-v2', parent=parent, cfg=asdict(cfg), plan=asdict(training),
                        rate_schedule='elapsed PPO seconds, cosine over 10800s after parent endpoint',
                        budget_seconds=budget)
    manifest = json.dumps(protocol, indent=2, sort_keys=True, allow_nan=False)
    metrics = folder / 'metrics.jsonl'
    generation = total_rows = steps = 0
    elapsed = 0.
    value_seconds = warm_end = 0.
    history = deque(maxlen=600)
    strikes = 0
    if continuation:
        if args.resume:
            if (folder / 'plan.json').read_text() != manifest:
                raise ValueError('P6-5 protocol or opponents changed')
            source, commit = committed(folder)
            if commit['seconds'] >= budget:
                raise ValueError('Endpoint is already complete')
            if commit['seconds'] >= protocol['pause_seconds']:
                check_release(folder, f'h{pause}')
            expected_log = commit['metrics']
            source_plan = json.loads(manifest)
        else:
            source = args.parent_run
            expected_log = parent['files']['metrics.jsonl']
            source_plan = json.loads((source / 'plan.json').read_text())
        weights = source/'h8' if iterative and not args.resume else source
        saved = load_checkpoint(weights / 'resume.pt', learner, rule_id=RULE)
        check_restored(learner, saved, source_plan, weights / 'policy.pt')
        extra = saved['extra']
        generation, total_rows = saved['generation'], saved['total_rows']
        elapsed, steps = extra['seconds'], extra['steps']
        value_seconds, warm_end = extra['value_seconds'], extra['warm_end']
        if (extra['plan'] != digest((folder if args.resume else source) / 'plan.json')
                or saved['total_episodes'] != generation*tables or saved['next_episode_id'] != generation*tables+1
                or generation < parent['generation'] or elapsed < parent['seconds']
                or (args.resume and (generation, elapsed, extra['log_bytes']) !=
                    (commit['generation'], commit['seconds'], commit['log_bytes']))):
            raise ValueError('Wrong continuation counters')
        history.extend(r for r in restore_log(metrics if args.resume else source / 'metrics.jsonl',
                       extra['log_bytes'], expected_log, generation, elapsed, total_rows, truncate=args.resume)
                       if iterative or r['generation'] > parent['generation'])
        strikes = extra.get('strikes', 0)
        if strikes >= 2:
            raise ValueError('Stopped by rolling safety checks')
        collector.sample_gen.set_state(extra['sample_rng'])
        learner.configure_plan(training)
        cfg.beta_play, cfg.beta_bid, cfg.entropy_coef, cfg.partner_loss_coef = protocol['cfg']['beta_play'], .09, .004, .020
        if asdict(cfg) != protocol['cfg']:
            raise ValueError('Restored optimizer config mismatch')
        if not args.resume:
            folder.mkdir(parents=True, exist_ok=False)
            (folder / 'plan.json').write_text(manifest)
            shutil.copyfile(source / 'metrics.jsonl', metrics)
        if elapsed < protocol['pause_seconds']:
            budget = protocol['pause_seconds']
        seed_hash = sha256()
        if args.resume:
            for g in range(parent['generation'], generation):
                first = PAIR_OFFSET+g*tables
                seed_hash.update(struct.pack(f'>{tables}Q', *(deal_seed(4242, j) for j in range(first, first+tables))))
            if seed_hash.hexdigest() != commit['seeds']['ordered_seed_sha256']:
                raise ValueError('Invalid ordered training seed digest')
        print(f"Restored {len(learner.optimizer.state)} AdamW states, adv_rms={learner.adv_rms:.6f}, "
              f"next episode={saved['next_episode_id']}, steps={steps}, actor step={generation+1-warm_generations}")
        del saved
    elif args.resume or extending:
        source = folder if args.resume else args.extend_from
        if args.resume and (folder / 'plan.json').read_text() != manifest:
            raise ValueError('PPO protocol or opponents changed')
        saved = load_checkpoint(source / 'resume.pt', learner, rule_id=RULE)
        generation, total_rows = saved['generation'], saved['total_rows']
        extra = saved['extra']
        if (extra['plan'] != digest(source / 'plan.json') or saved['total_episodes'] != generation * tables
                or saved['next_episode_id'] != generation * tables + 1):
            raise ValueError('Checkpoint and training run mismatch')
        elapsed, steps = extra['seconds'], extra['steps']
        value_seconds, warm_end = extra['value_seconds'], extra['warm_end']
        collector.sample_gen.set_state(extra['sample_rng'])
        if extending and not args.resume:
            if (generation != parent['generation'] or elapsed != parent['seconds']
                    or extra['log_bytes'] != (source / 'metrics.jsonl').stat().st_size
                    or saved['training_plan'] != json.loads((source / 'plan.json').read_text())['plan']
                    or len(learner.optimizer.state) != len(list(model.parameters()))):
                raise ValueError('Incomplete one-hour optimizer or checkpoint boundary')
            # load_checkpoint restored the old plan and AdamW. Only change the plan.
            learner.configure_plan(training)
            folder.mkdir(parents=True, exist_ok=False)
            (folder / 'plan.json').write_text(manifest)
            shutil.copyfile(source / 'metrics.jsonl', metrics)
            print(f"Restored {len(learner.optimizer.state)} AdamW tensors, "
                  f"adv_rms={learner.adv_rms:.6f}, next episode={saved['next_episode_id']}")
        # An interrupted generation can leave uncommitted records after the checkpoint.
        with metrics.open('r+b') as f:
            if f.seek(0, 2) < extra['log_bytes']:
                raise ValueError('Incomplete training log')
            f.truncate(extra['log_bytes'])
        del saved
    else:
        folder.mkdir(parents=True, exist_ok=False)
        (folder / 'plan.json').write_text(manifest)
    log = stack.enter_context(metrics.open('ab'))
    stopping = False

    def stop(*_):
        nonlocal stopping
        stopping = True

    for sig in (signal.SIGTERM, signal.SIGINT):
        previous = signal.signal(sig, stop)
        stack.callback(signal.signal, sig, previous)

    def save():
        if args.smoke:
            return
        count = generation * tables
        dest = folder
        if continuation:
            old = committed(folder)[0] if (folder / 'latest.json').exists() else None
            name = 'roll1' if old == folder / 'roll0' else 'roll0'
            if elapsed >= budget:
                name = f'h{pause if budget == protocol["pause_seconds"] else target}'
            dest = folder / name
            dest.mkdir(exist_ok=not (dest / 'commit.json').exists())
        save_checkpoint(dest / 'resume.pt', learner, RULE, generation, count+1, total_rows, count, tables,
                        extra=dict(plan=digest(folder / 'plan.json'), seconds=elapsed, steps=steps,
                                   value_seconds=value_seconds, warm_end=warm_end,
                                   sample_rng=collector.sample_gen.get_state(), log_bytes=log.tell(),
                                   **({'strikes': strikes} if continuation else {})))
        save_policy_only(dest / 'policy.pt', learner.publish(), RULE, generation, total_rows)
        if continuation:
            log_hash = digest(metrics)
            ids = reserve_range(name, protocol['seed_start'], PAIR_OFFSET+count, log_hash, seed_hash.hexdigest())
            validate_disjoint(reserve_range('parent', PAIR_OFFSET, protocol['seed_start'], parent['files']['metrics.jsonl']),
                              ids, reserve_range('smoke', SMOKE_OFFSET, SMOKE_OFFSET+(1<<56), protocol['code']))
            commit = dict(snapshot=name, generation=generation, seconds=elapsed, plan=digest(folder/'plan.json'),
                          log_bytes=log.tell(), metrics=log_hash, seeds=ids,
                          **{f: digest(dest/f) for f in ('resume.pt', 'policy.pt')})
            atomic_json(dest / 'commit.json', commit)
            atomic_json(folder / 'latest.json', commit)
            if old and old.name in ('roll0', 'roll1'):
                for f in ('resume.pt', 'policy.pt', 'commit.json'):
                    (old / f).unlink()
                old.rmdir()
        print(f'Saved generation {generation} after {elapsed:.1f} training seconds', flush=True)

    print(f'Start at generation {generation}, {model.count_parameters()["total"]:,} trainable parameters, '
          f'{tables} tables per generation, budget {budget:.0f}s', flush=True)
    last_save = elapsed
    while elapsed < budget and not stopping:
        started = time.perf_counter()
        generation += 1
        name, plan = schedule(generation, tables, paired=paired, smoke=args.smoke,
                              after=parent.get('rotation_origin', parent['generation']) if continuation else None)
        other = players[name]
        preheating = generation <= warm_generations
        actor_step = max(0, generation - warm_generations)
        current = reference if preheating else learner.publish()
        batch, stats = collector.games(current, other, plan, balanced=paired)
        episodes = collector.pool.episode_results(include_actions=False)
        exposure = collect_stats(episodes, other is not None, paired=paired)
        if continuation:
            exposure.update(check_deals(episodes, plan))
        if preheating:
            value_loss, opt_steps = learner.warm_value(batch, VALUE_LR)
            if generation == warm_generations:
                if any(not torch.equal(v.cpu(), initial[k]) for k, v in model.named_parameters()
                       if not k.startswith('critic_head.')):
                    raise RuntimeError('Critic warmup modified actor or auxiliary weights')
        else:
            if continuation:
                rate = continuation_rate(elapsed-parent['seconds'], iterative=iterative)
            elif extending:
                rate = cosine_rate(elapsed, parent['seconds'], budget, lr, final_lr)
            else:
                rate = actor_rate(actor_step, elapsed, warm_end, lr, final_lr, args.smoke) if paired else None
            result = learner.update(batch, generation=generation, learning_rate=rate, reference=reference,
                                    play_reference=play_reference)
            value_loss, opt_steps = result.loss_v, result.opt_steps
        torch.cuda.synchronize()
        duration = time.perf_counter() - started
        if preheating:
            value_seconds += duration
        if not preheating or args.smoke:
            elapsed += duration
        if actor_step == WARMUP:
            warm_end = elapsed
        total_rows += batch.num_rows
        steps += opt_steps
        event = dict(generation=generation, opponent=name, seconds=elapsed, value_seconds=value_seconds,
                     stage='critic' if preheating else 'ppo', actor_step=actor_step, rows=batch.num_rows,
                     total_rows=total_rows, steps=opt_steps, excluded_bids=stats.num_rows-batch.num_rows,
                     lr=learner.optimizer.param_groups[0]['lr'], value=value_loss,
                     peak_gib=torch.cuda.max_memory_reserved() / 2**30, **exposure)
        if continuation or extending:
            event.update(protocol=protocol['version'], beta_play=cfg.beta_play, beta_bid=cfg.beta_bid)
        if not preheating:
            event.update(updated=result.updated_rows, loss=result.loss_total, kl=result.approx_kl,
                         kl_stop=result.kl_early_stopped, entropy=result.entropy, grad=result.grad_norm_pre,
                         max_batch_kl=max(result.minibatch_kl), anchor=result.loss_anchor,
                         clip=result.ppo_clip_frac, forced=stats.forced_train_rows,
                         **(result.reference_stats or {}))
        if paired and (actor_step % 120 == 0 and not preheating or
                       generation == warm_generations or elapsed >= budget):
            event['relative_l2'] = drift(model, initial)
        if continuation:
            if event['peak_gib'] > 12:
                raise RuntimeError('Exceeded 12 GiB')
            ordered = struct.pack(f'>{tables}Q', *(p.seed for p in plan))
            seed_hash.update(ordered)
            event.update(duration=duration, first_episode=plan[0].episode_id, seed_digest=sha256(ordered).hexdigest())
            history.append(event)
            if (generation-parent['generation']) % 120 == 0:
                w = event['window'] = window_report(history)
                bad = len(history) == 600 and (w['fuse_rate'] > .03 or w['fraction'] < .98)
                if not iterative:
                    strikes = strikes+1 if bad else 0
            if iterative and rolling_stop(history):
                strikes = 2
            if strikes >= 2:
                stopping = True
                print('Rolling KL/update gate failed', window_report(history), flush=True)
        log.write((json.dumps(event, allow_nan=False) + '\n').encode())
        log.flush()
        if generation <= len(rotation) or generation % 60 == 0 or generation == warm_generations:
            print(f"{generation} {name} critic={value_seconds:.1f}s clock={elapsed:.1f}s "
                  f"v={value_loss:.4f} kl={event.get('kl',0):.5f} bid={event.get('entropy_bid',0):.4f}", flush=True)
        if (generation == warm_generations or elapsed - last_save >= 900) and elapsed < budget and not stopping:
            save()
            last_save = elapsed
        del batch
    if continuation and generation == parent['generation']:
        raise SystemExit(130)
    save()
    if elapsed < budget or strikes >= 2:
        raise SystemExit(130)
    if args.smoke:
        print('Smoke complete. No training weights exported.', flush=True)
        return
    endpoint = committed(folder)[0] if continuation else folder
    policy, info = arena.load_policy(endpoint / 'policy.pt', torch.device('cpu'))
    initial, _, _ = initialize(args.start)
    changed = [k for k, v in model.named_parameters() if not torch.equal(v.cpu(), initial.state_dict()[k])]
    if (len(changed) != len(list(model.parameters())) or any(not torch.isfinite(p).all() for p in model.parameters())
            or any(not torch.equal(v, model.state_dict()[k].cpu()) for k, v in policy.state_dict().items())):
        raise RuntimeError('Incomplete training or policy export')
    summary = dict(policy=info, seconds=elapsed, value_seconds=value_seconds, warm_generations=warm_generations,
                   actor_generations=generation-warm_generations, generations=generation, episodes=generation*tables,
                   total_rows=total_rows, steps=steps, changed_tensors=len(changed), metrics=digest(metrics))
    if paired:
        summary['relative_l2'] = drift(model, initial.state_dict())
    if extending or continuation:
        summary.update(version=protocol['version'], parent=parent, added_seconds=elapsed-parent['seconds'],
                       added_generations=generation-parent['generation'])
    atomic_json(endpoint / 'summary.json', summary)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--start', type=Path, default=Path('runs/p6-3/cold/unified_v1'))
    p.add_argument('--smoke', action='store_true', help='Five minutes including 12 value-only generations')
    p.add_argument('--p53', type=Path, required=True)
    p.add_argument('--champ139533', type=Path, default=Path('runs/p5-2/p5-139533/policy_latest.pt'))
    p.add_argument('--champ157241', type=Path, default=Path('runs/p5-4/p5-157241/policy_latest.pt'))
    p.add_argument('--config', type=Path, default=Path('configs/train_default.yaml'))
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--hours', type=float, default=1.)
    p.add_argument('--lr', type=float)
    p.add_argument('--final-lr', type=float)
    p.add_argument('--decay', type=int)
    p.add_argument('--resume', action='store_true')
    p.add_argument('--extend-from', type=Path, help='P6-4 one-hour run to extend into a separate --out directory')
    p.add_argument('--protocol', choices=['p6-5-a', ITERATIVE])
    p.add_argument('--parent-run', type=Path)
    p.add_argument('--target-hours', type=int, choices=[8, 12])
    p.add_argument('--pause-at-hours', type=int, choices=[6, 10])
    args = p.parse_args()
    if not math.isfinite(args.hours) or args.hours <= 0:
        p.error('Expected positive training hours')
    with ExitStack() as stack:
        run(args, stack)


if __name__ == '__main__':
    main()
