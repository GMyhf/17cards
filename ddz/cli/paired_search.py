"""Paired complete games with the same isolated adaptive3 worker as the advisor.

A block is one independently drawn deal. Use a balanced focal seat rotation for
native auctions and a balanced focal role rotation under the shared controller.
Both orientations (solo, then team) have the same focal seat. Targeted farmer
and landlord blocks are separate from the equal-opponent score.
"""
from __future__ import annotations

import argparse
from contextlib import ExitStack, closing
import json
from pathlib import Path
import time

import numpy as np
import torch

from ddz import _ddz_cpp, _ddz_search_cpp
from ddz.cli.check_opponents import observation
from ddz.env.env import Env
from ddz.env.types import Phase
from ddz.eval.assets import digest
from ddz.eval.douzero import DouZero
from ddz.eval.perfect import PerfectDou
from ddz.eval.public import fixed_bid
from ddz.search.deadline import load_search_profile
from ddz.search.watchdog import TimedSearch
from ddz.train.arena import load_policy, replay

RULE = 'classic_rob_v1'
OPPONENTS = ('perfectdou', 'douzero-adp', 'douzero-wp')
ARMS = ('candidate', 'reference')


def shared_landlord(seed):
    """Resolve the public controller before allocating roles, without rejecting deals."""
    env = Env()
    env.reset(seed, RULE)
    while env.phase != Phase.PLAY:
        actions = {}
        for seat in env.pending():
            legal, obs = observation(env, seat)
            actions[seat] = legal[int(fixed_bid(obs)[0])]
        result = env.step(actions)
        if result.done or result.liveness_fault:
            raise ValueError('Unresolved auction')
    return env.landlord


def lineups(seed, tasks, position, reverse):
    """Each specification gives the protocol, opponent, focal seat and three actors."""
    if not 0 <= position < 3 or not tasks or len(set(tasks)) != len(tasks):
        raise ValueError('Invalid rotation')
    if 'focus' in tasks and 'shared' in tasks:
        raise ValueError('Do not duplicate a targeted role within a deal')
    landlord = shared_landlord(seed) if {'shared', 'focus'}.intersection(tasks) else None
    arms = ARMS[::-1] if reverse else ARMS
    for task in tasks:
        if task == 'direct':
            for one, two in (arms, arms[::-1]):
                yield task, 'direct', position, [one if s == position else two for s in range(3)]
        elif task in ('shared', 'free', 'focus'):
            j = position if task == 'free' else (landlord + (position if task == 'shared' else 0)) % 3
            for opp in OPPONENTS:
                for solo in (True, False):
                    if task == 'focus' and opp != ('douzero-wp' if solo else 'perfectdou'):
                        continue
                    for who in arms:
                        yield task, opp, j, [who if (s == j) == solo else opp for s in range(3)]
        else:
            raise ValueError('Unknown task')


def fixed_seats(task, seats):
    return tuple(i for i, name in enumerate(seats) if task in ('shared', 'focus') or name in OPPONENTS)


def block_scores(block):
    """One score per matched deal, without giving supplementary role games extra weight."""
    raw = {}
    for row in block['tables']:
        task, opp, j = row['task'], row['opponent'], row['focal']
        payoff = row['reward'][j]
        name = row['seats'][j]
        if task == 'direct':
            raw[task, opp, name] = payoff
            continue
        solo = name in ARMS
        who = name if solo else row['seats'][(j+1) % 3]
        if task != 'focus':
            raw[task, opp, who, solo] = payoff
        if task in ('shared', 'focus') and j == row['landlord']:
            role, score = ('landlord', payoff) if solo else ('pair', -payoff/2)
            raw[opp, role, who] = score
    scores = {}
    a, b = ARMS
    for task in block['case']['tasks']:
        if task == 'direct':
            scores['direct'] = (raw[task, task, a] - raw[task, task, b])/2
        elif task in ('shared', 'free'):
            for arm in ARMS:
                for opp in OPPONENTS:
                    scores[task, opp, arm] = (raw[task, opp, arm, True] - raw[task, opp, arm, False])/2
                scores[task, 'equal', arm] = sum(scores[task, o, arm] for o in OPPONENTS)/3
    for opp in OPPONENTS:
        for role in ('landlord', 'pair'):
            if (opp, role, a) in raw:
                for arm in ARMS:
                    score = raw[opp, role, arm]
                    scores[role, opp, arm] = score
                    scores[role + '_win_pp', opp, arm] = 100. * (score > 0)
    result = {'direct': scores.pop('direct')} if 'direct' in scores else {}
    for (metric, opp, arm), score in scores.items():
        key = f'{metric}/{opp}/'
        result[key+arm] = score
        if arm == a:
            result[key+'change'] = score - scores[metric, opp, b]
    return result


def play(seed, stream, spec, engines, cache):
    task, opp, focal, seats = spec
    fixed = fixed_seats(task, seats)
    env = Env()
    env.reset(seed, RULE)
    calls, declines, picks, log = [0]*3, [0]*3, [], []
    start = time.perf_counter()
    while True:
        choices = {}
        for s in env.pending():
            name = seats[s]
            legal = env.legal(s)
            if len(legal) == 1:
                idx = 0
            elif (s in fixed and env.phase != Phase.PLAY) or name in OPPONENTS:
                _, obs = observation(env, s)
                fn = fixed_bid if env.phase != Phase.PLAY else engines[name].choose
                idx = int(fn(obs)[0])
            else:
                view = env.observe(s)
                # Common random numbers depend on the public turn, never on the deal seed.
                key = (stream, s, env.redeal_count, int(view.phase), view.hist_len)
                token = (name, key, view.cards.tobytes(), view.public.tobytes(), view.hist.tobytes(),
                         view.mask.tobytes(), tuple(a.raw for a in legal))
                cached = cache.get(token)
                if cached is None:
                    engine = engines[name]
                    rng = np.random.default_rng(key)
                    before = time.perf_counter_ns()
                    d = engine.analyze(view, legal, rng=rng)
                    elapsed = (time.perf_counter_ns() - before) / 1.e6
                    if engine.error:
                        raise RuntimeError(engine.error)
                    idx = legal.index(d.action)
                    cached = dict(idx=idx, ms=elapsed, mode=d.mode, worlds=d.worlds_completed,
                                  discarded=d.discarded_batches, switched=d.switched_from_prior)
                    # Partial sampled endgames, just like incomplete rollouts,
                    # can depend on transient clock load. Only reuse full work.
                    if (not d.discarded_batches and elapsed < engine.profile.hard_deadline_ms
                            and (d.mode in ('bid_policy', 'endgame_enum')
                                 or d.worlds_completed == engine.profile.max_worlds)):
                        cache[token] = cached
                    hit = False
                else:
                    idx = cached['idx']
                    hit = True
                log.append(dict(ply=len(picks), seat=s, play=env.phase == Phase.PLAY, hit=hit, **cached))
            if not 0 <= idx < len(legal):
                raise ValueError('Illegal action')
            choices[s] = legal[idx]
            if env.phase == Phase.CALL:
                calls[s] += 1
                declines[s] += int(idx == 0)
            picks.append(idx)
        result = env.step(choices)
        if result.liveness_fault:
            raise RuntimeError('Liveness fault')
        if result.done:
            row = dict(task=task, opponent=opp, focal=focal, seats=seats, seed=seed, rule_id=RULE,
                       reward=result.reward.tolist(), landlord=env.landlord, robs=env.robs, bombs=env.bombs,
                       rockets=env.rockets, spring=result.spring, redeals=env.redeal_count, calls=calls,
                       declines=declines, liveness_fault=False, picks=picks, decisions=log,
                       seconds=time.perf_counter()-start)
            replay(row, fixed_bidders=fixed)
            return row


def verify_block(case, block):
    if block['case'] != case:
        raise ValueError('Wrong seed or design')
    specs = lineups(case['seed'], case['tasks'], case['position'], case['reverse'])
    for row, spec in zip(block['tables'], specs, strict=True):
        task, opp, focal, seats = spec
        if ((row['task'], row['opponent'], row['focal'], row['seats']) != spec
                or row['seed'] != case['seed'] or row['rule_id'] != RULE):
            raise ValueError('Mismatched table')
        if task in ('shared', 'focus') and (focal-row['landlord']) % 3 != (
                case['position'] if task == 'shared' else 0):
            raise ValueError('Incorrect focal role')
        replay(row, fixed_bidders=fixed_seats(task, seats))
        for d in row['decisions']:
            if seats[d['seat']] not in ARMS or row['picks'][d['ply']] != d['idx']:
                raise ValueError('Inconsistent search trace')


def run(args):
    if digest(args.protocol) != args.sha256:
        raise ValueError('Protocol digest mismatch')
    p = json.loads(args.protocol.read_text())
    cases = p['cases']
    if (len({c['seed'] for c in cases}) != len(cases) or len({c['stream'] for c in cases}) != len(cases)
            or not all(c['seed'] >> 62 == (2 if p['pilot'] else 3) for c in cases)):
        raise ValueError('Duplicate or invalid deal/stream')
    profile = load_search_profile('adaptive3')
    if p['profile'] != profile.profile_hash():
        raise ValueError('Profile changed')
    if any(digest(Path(path)) != expected for path, expected in p['code'].items()):
        raise ValueError('Evaluation code changed')
    torch.set_num_threads(1)
    cpu = torch.device('cpu')
    path = args.out/'matches.jsonl'
    manifest = args.out/'run.json'
    args.out.mkdir(parents=True, exist_ok=args.resume)
    with ExitStack() as stack:
        engines = {}
        sources = {}
        for tag in ARMS:
            policy, meta = load_policy(Path(p[tag]['path']), cpu, expected_sha256=p[tag]['sha256'])
            if meta['trained_rule'] != RULE:
                raise ValueError('Rule mismatch')
            engines[tag] = stack.enter_context(TimedSearch(policy, profile, 'cuda'))
            sources[tag] = meta
        for opp in OPPONENTS:
            engines[opp] = (stack.enter_context(closing(PerfectDou(1))) if opp == 'perfectdou'
                            else DouZero(opp, cpu))
            sources[opp] = engines[opp].meta
        run_info = dict(protocol=args.sha256, profile=p['profile'], device=torch.cuda.get_device_name(),
                        torch=str(torch.__version__), sources=sources, code=digest(Path(__file__)),
                        engine=digest(Path(_ddz_cpp.__file__)), search=digest(Path(_ddz_search_cpp.__file__)))
        encoded = json.dumps(run_info, indent=2, sort_keys=True)
        done = 0
        if args.resume:
            if manifest.read_text() != encoded:
                raise ValueError('Runtime changed')
            with path.open('r+b') as f:
                while raw := f.readline():
                    if not raw.endswith(b'\n'):
                        f.truncate(f.tell()-len(raw))
                        break
                    verify_block(cases[done], json.loads(raw))
                    done += 1
        else:
            manifest.write_text(encoded)
        with path.open('a') as out:
            for i in range(done, len(cases)):
                start = time.perf_counter()
                c = cases[i]
                cache = {}
                tables = [play(c['seed'], c['stream'], spec, engines, cache) for spec in
                          lineups(c['seed'], c['tasks'], c['position'], c['reverse'])]
                seconds = time.perf_counter() - start
                block = dict(case=c, tables=tables, seconds=seconds)
                block['scores'] = block_scores(block)
                print(json.dumps(block, separators=(',', ':')), file=out, flush=True)
                print(f"{i+1}/{len(cases)} blocks, {len(tables)} tables, {seconds:.2f}s", flush=True)
    summary = dict(protocol=args.sha256, blocks=len(cases), matches_sha256=digest(path), run=digest(manifest))
    (args.out/'summary.json').write_text(json.dumps(summary, indent=2))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--protocol', required=True, type=Path)
    parser.add_argument('--sha256', required=True)
    parser.add_argument('--out', required=True, type=Path)
    parser.add_argument('--resume', action='store_true')
    run(parser.parse_args())
