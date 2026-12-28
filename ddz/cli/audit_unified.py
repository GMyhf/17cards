"""Frozen public-state drift audit. Only labels use hidden cards or future actions."""
from __future__ import annotations

import argparse
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
import torch

from ddz import _ddz_cpp
from ddz.eval.assets import digest
from ddz.eval.public import fixed_bid
from ddz.nn.partner import partner_targets
from ddz.obs.csr import segment_entropy, segment_log_softmax, segment_owner
from ddz.train import arena
from ddz.train.champion import atomic_json
from ddz.train.distill import initialize, opponent, OPPONENTS, RULE
from ddz.train.league import deal_seed
from ddz.train.seed_registry import reserve_range, validate_disjoint

START = (1 << 61) + (3 << 40)
CHUNK = 96
PER_OPPONENT = 3072


def read(path):
    return json.loads(path.read_text())


def specs(start):
    for i in range(CHUNK):
        seats = [int((s == i % 3) == bool(i % 2)) for s in range(3)]
        yield _ddz_cpp.EpisodeSpec(i, deal_seed(4242, START+start+i), RULE, seats)


def freeze(folder, teacher):
    """Natural deals with all six lineups under each auction protocol."""
    folder.mkdir(exist_ok=False)
    path = folder/'games.jsonl'
    pool = _ddz_cpp.EnvPool(8, CHUNK//8, False)
    ordered = sha256()
    sources = {}
    with path.open('x') as f:
        for j, name in enumerate(OPPONENTS):
            with opponent(name, torch.device('cpu')) as other:
                sources[name] = other.meta
                for k in range(0, PER_OPPONENT, CHUNK):
                    plan = list(specs(j*PER_OPPONENT+k))
                    pool.reset_generation(plan)
                    while not pool.is_done():
                        batches = pool.gather_batches(True, 16)
                        picks = []
                        for b in batches:
                            if b['policy_id'] == 1:
                                picks.append(other.choose(b))
                                continue
                            choice = arena.greedy(teacher, b, 'cpu', False, False)
                            shared = (b['slot_ids']//6 % 2 == 1) & (b['public'][:, 3] == 0)
                            if shared.any():
                                choice[shared] = fixed_bid(b)[shared]
                            picks.append(choice)
                        local = np.concatenate(picks)
                        pool.step_batches(np.concatenate([b['slot_ids'] for b in batches]),
                                          np.concatenate([b['seats'] for b in batches]), local,
                                          np.zeros(len(local), np.float32))
                    results = sorted(pool.episode_results(), key=lambda x: x['episode_id'])
                    for p, row in zip(plan, results, strict=True):
                        if row['liveness_fault'] or row['seed'] != p.seed or sum(row['reward']):
                            raise ValueError('Invalid audit table')
                        ordered.update(p.seed.to_bytes(8, 'big'))
                        print(json.dumps([p.seed, row['picks']]), file=f)
    n = len(OPPONENTS)*PER_OPPONENT
    return dict(tables=n, opponents=sources, traces=digest(path), code=digest(Path(__file__)),
                seeds=reserve_range('audit', START, START+n, digest(path), ordered.hexdigest()))


def top(logits, offsets):
    scores = logits.numpy()
    starts = offsets[:-1]
    maxima = np.maximum.reduceat(scores, starts)
    if not np.isfinite(scores).all():
        raise FloatingPointError('Nonfinite audit logits')
    return np.minimum.reduceat(np.where(scores == np.repeat(maxima, np.diff(offsets)),
                                        np.arange(len(scores)), len(scores)), starts)


def divergence(p, q, owner, n):
    return p.new_zeros(n).scatter_add_(0, owner, p.exp()*(p-q))


@torch.inference_mode()
def compare_snapshots(path, teacher, models):
    """Replay identical trajectories. FP32, full CSR, neither greedy masking nor sampled-action KL."""
    pool = _ddz_cpp.EnvPool(8, CHUNK//8, False)
    totals = {k: Counter() for k in ('play', 'bid', 'landlord', 'down', 'up', 'joint', 'action')}
    state_hash = sha256()
    with path.open() as f:
        for start in range(0, len(OPPONENTS)*PER_OPPONENT, CHUNK):
            plan = list(specs(start))
            seeds, picks = zip(*(json.loads(next(f)) for _ in plan))
            if list(seeds) != [p.seed for p in plan]:
                raise ValueError('Wrong audit deal')
            pool.reset_prefixes(plan, list(picks))
            if not pool.is_done():
                raise ValueError('Incomplete audit replay')
            b = pool.build_train_batch(True, 16, True)
            for key in ('cards', 'public', 'hist', 'mask', 'legal_rec', 'offsets'):
                state_hash.update(b[key].tobytes())
            labels = partner_targets(b)
            obs, legal = arena.actor_inputs(teacher, b, 'cpu')
            owner = segment_owner(legal.offsets, total_actions=len(legal.rec))
            choices = top(teacher.act_logits(obs, legal, owner=owner), b['offsets'])
            discretionary = np.diff(b['offsets']) > 1
            play = discretionary & (b['public'][:, 3] == 1)
            rows = dict(play=play, bid=discretionary & ~play, landlord=play & (b['public'][:, 15] == 1),
                        down=play & (b['public'][:, 17] == 1), up=play & (b['public'][:, 16] == 1),
                        joint=play & (labels[:, 0] == 1), action=play & (labels[:, 2] >= 0))
            for k, mask in rows.items():
                totals[k]['n'] += int(mask.sum())
            probs, best = {}, {}
            for name, model in models.items():
                h = model.encode(obs)
                logits = model.logits(h, obs, legal, owner)
                lp = probs[name] = segment_log_softmax(logits, legal.offsets, owner)
                pred = best[name] = top(logits, b['offsets'])
                ent = segment_entropy(lp, legal.offsets, owner).numpy()
                joint, action, _ = model.partner_head(h)
                for k, mask in rows.items():
                    if k in ('joint', 'action'):
                        scores, col = (joint, 1) if k == 'joint' else (action, 2)
                        correct = scores.argmax(1).numpy() == labels[:, col]
                    else:
                        correct = pred == choices
                        totals[k][name+'_entropy'] += float(ent[mask].sum(dtype=np.float64))
                    totals[k][name+'_accuracy'] += int(correct[mask].sum())
            for src in probs:
                for dst in probs:
                    if src == dst:
                        continue
                    kl = divergence(probs[src], probs[dst], owner, len(play)).numpy()
                    for k in ('play', 'bid', 'landlord', 'down', 'up'):
                        mask = rows[k]
                        totals[k][src+'_to_'+dst] += float(kl[mask].sum(dtype=np.float64))
                        totals[k][src+'_vs_'+dst+'_flips'] += int((best[src][mask] != best[dst][mask]).sum())
        if f.readline():
            raise ValueError('Extra audit rows')
    return dict(states=state_hash.hexdigest(), **{k: dict(n=v['n'], **{
        key: a/v['n'] for key, a in v.items() if key != 'n'}) for k, v in totals.items()})


def snapshot(folder, cold, expected):
    if digest(folder/'policy.pt') != expected:
        raise ValueError('Invalid policy digest')
    model, _, _ = initialize(cold)
    raw = torch.load(folder/'resume.pt', map_location='cpu', weights_only=True)
    model.load_state_dict(raw['model'], strict=True)
    actor, info = arena.load_policy(folder/'policy.pt', torch.device('cpu'))
    if (info['generation'] != raw['generation'] or model.cfg != actor.cfg or
            any(not torch.equal(param, raw['model'][key]) for key, param in actor.state_dict().items())):
        raise ValueError('Mismatched training heads and actor')
    return model.eval()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--rl', type=Path, required=True)
    parser.add_argument('--milestone', choices=('h6', 'h8', 'h10', 'h12'))
    args = parser.parse_args()
    torch.set_num_threads(1)
    plan = read(args.rl/'plan.json')
    cold = Path(plan['sources']['start']['path']).parent
    parent = Path(plan['parent']['path'])
    iterative = plan['version'] == 'p6-5-iter'
    if iterative != (args.milestone in ('h10', 'h12')):
        parser.error('Expected a matching milestone, h10/h12 must reuse the frozen h8 holdout')
    base = (parent if iterative else args.rl).parent/'validation'
    if iterative:
        parent = parent/'h8'
        if (digest(base/'protocol.json') != '1514a7e48cacac238b063423f8d0c47def9b0f82a93d1d07c03816925940e368'
                or digest(parent/'audit.json') != 'b16c1a7b9336a91972f4becdfa004c201c59a3ad3c8af44100495357e701bc81'):
            raise ValueError('Wrong eight-hour baseline or holdout')
    source = plan['sources']['p5-3']
    teacher, _ = arena.load_policy(Path(source['path']), torch.device('cpu'), expected_sha256=source['sha256'])
    if not args.milestone:
        meta = freeze(base, teacher)
        atomic_json(base/'protocol.json', meta)
    meta = read(base/'protocol.json')
    if digest(base/'games.jsonl') != meta['traces'] or (not iterative and digest(Path(__file__)) != meta['code']):
        raise ValueError('Audit implementation or deals changed')
    model, _, identity = initialize(cold)
    if (identity['sha256'] != plan['sources']['start']['sha256'] or digest(cold/'critic.pt') != plan['critic']
            or digest(parent/'resume.pt') != plan['parent']['files']['resume.pt']):
        raise ValueError('Changed reference model')
    models = dict(cold=model.eval())
    models['h8' if iterative else 'h4'] = snapshot(parent, cold, plan['parent']['files']['policy.pt'])
    dest = base
    if args.milestone:
        dest = args.rl/args.milestone
        commit = read(dest/'commit.json')
        validate_disjoint(meta['seeds'], commit['seeds'])
        if digest(dest/'resume.pt') != commit['resume.pt'] or digest(args.rl/'plan.json') != commit['plan']:
            raise ValueError('Invalid milestone')
        models['current'] = snapshot(dest, cold, commit['policy.pt'])
    result = compare_snapshots(base/'games.jsonl', teacher, models)
    if args.milestone:
        before = read((parent if iterative else base)/'audit.json')
        if before['states'] != result['states'] or any(
                result[k][key.replace('current', 'h8') if iterative else key] != value
                for k in ('play', 'bid', 'joint', 'action') for key, value in before[k].items()
                if not iterative or 'h4' not in key):
            raise ValueError('Public positions or baseline drift changed')
        if iterative:
            if result['states'] != plan['holdout'] or before['policy'] != plan['play_reference']['sha256']:
                raise ValueError('Mismatched eight-hour actor or holdout')
            result.update(code=digest(Path(__file__)), reference=before['policy'],
                          kl_ref_play=result['play']['current_to_h8'],
                          kl_cold_play=result['play']['current_to_cold'])
        result['policy'] = commit['policy.pt']
    result['protocol'] = digest(base/'protocol.json')
    atomic_json(dest/'audit.json', result)
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
