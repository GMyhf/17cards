"""Full-network PPO from a P6 policy/critic pair against real, frozen opponents."""
from __future__ import annotations

import argparse
from contextlib import ExitStack
from dataclasses import asdict, replace
import json
import math
from pathlib import Path
import shutil
import signal
import time

import torch
import yaml

from ddz import _ddz_cpp
from ddz.env.rules import load_rule_spec
from ddz.eval.assets import digest
from ddz.eval.public import fixed_bid
from ddz.train import arena
from ddz.train.checkpoint import load_checkpoint, save_checkpoint, save_policy_only
from ddz.train.collector import Collector
from ddz.train.curriculum import TrainingPlan
from ddz.train.distill import OPPONENTS, RULE, initialize, opponent
from ddz.train.league import deal_seed
from ddz.train.learner import Learner, LearnerConfig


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


def schedule(generation, tables, *, paired=False, smoke=False):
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


def run(args, stack):
    device = torch.device('cuda')
    torch.set_num_threads(1)
    torch.manual_seed(6201)
    torch.cuda.set_per_process_memory_fraction(min(.72, torch.cuda.get_per_process_memory_fraction()))
    hw = yaml.safe_load(args.config.read_text())
    rule = load_rule_spec(RULE)
    model, origin, identity = initialize(args.start)
    paired = hasattr(model, 'partner_head')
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
    if extending:
        parent = extension_source(args.extend_from, protocol)
        budget = parent['seconds'] + 3 * 3600
        lr, final_lr = 2.e-5, 8.e-6
        cfg.lr, cfg.beta_play = lr, .025
        training = replace(training, start=parent['generation'], lr=lr, lr_final=final_lr, decay_gens=5500)
        protocol.update(version='p6-4-v2', parent=parent, cfg=asdict(cfg), plan=asdict(training),
                        rate_schedule='elapsed PPO seconds, cosine over 10800s after parent endpoint',
                        budget_seconds=budget)
    manifest = json.dumps(protocol, indent=2, sort_keys=True, allow_nan=False)
    folder = args.out
    latest = folder / 'resume.pt'
    metrics = folder / 'metrics.jsonl'
    generation = total_rows = steps = 0
    elapsed = 0.
    value_seconds = warm_end = 0.
    if args.resume or extending:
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
        save_checkpoint(latest, learner, RULE, generation, count+1, total_rows, count, tables,
                        extra=dict(plan=digest(folder / 'plan.json'), seconds=elapsed, steps=steps,
                                   value_seconds=value_seconds, warm_end=warm_end,
                                   sample_rng=collector.sample_gen.get_state(), log_bytes=log.tell()))
        save_policy_only(folder / 'policy.pt', learner.publish(), RULE, generation, total_rows)
        print(f'Saved generation {generation} after {elapsed:.1f} training seconds', flush=True)

    print(f'Start at generation {generation}, {model.count_parameters()["total"]:,} trainable parameters, '
          f'{tables} tables per generation, budget {budget:.0f}s', flush=True)
    last_save = elapsed
    while elapsed < budget and not stopping:
        started = time.perf_counter()
        generation += 1
        name, plan = schedule(generation, tables, paired=paired, smoke=args.smoke)
        other = players[name]
        preheating = generation <= warm_generations
        actor_step = max(0, generation - warm_generations)
        current = reference if preheating else learner.publish()
        batch, stats = collector.games(current, other, plan, balanced=paired)
        exposure = collect_stats(collector.pool.episode_results(include_actions=False), other is not None, paired=paired)
        if preheating:
            value_loss, opt_steps = learner.warm_value(batch, VALUE_LR)
            if generation == warm_generations:
                if any(not torch.equal(v.cpu(), initial[k]) for k, v in model.named_parameters()
                       if not k.startswith('critic_head.')):
                    raise RuntimeError('Critic warmup modified actor or auxiliary weights')
        else:
            if extending:
                rate = cosine_rate(elapsed, parent['seconds'], budget, lr, final_lr)
            else:
                rate = actor_rate(actor_step, elapsed, warm_end, lr, final_lr, args.smoke) if paired else None
            result = learner.update(batch, generation=generation, learning_rate=rate, reference=reference)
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
        if extending:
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
        log.write((json.dumps(event, allow_nan=False) + '\n').encode())
        log.flush()
        if generation <= len(rotation) or generation % 60 == 0 or generation == warm_generations:
            print(f"{generation} {name} critic={value_seconds:.1f}s clock={elapsed:.1f}s "
                  f"v={value_loss:.4f} kl={event.get('kl',0):.5f} bid={event.get('entropy_bid',0):.4f}", flush=True)
        if (generation == warm_generations or elapsed - last_save >= 900) and elapsed < budget and not stopping:
            save()
            last_save = elapsed
        del batch
    save()
    if elapsed < budget:
        raise SystemExit(130)
    if args.smoke:
        print('Smoke complete. No training weights exported.', flush=True)
        return
    policy, info = arena.load_policy(folder / 'policy.pt', torch.device('cpu'))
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
    if extending:
        summary.update(version=protocol['version'], parent=parent, added_seconds=elapsed-parent['seconds'],
                       added_generations=generation-parent['generation'])
    (folder / 'summary.json').write_text(json.dumps(summary, indent=2, allow_nan=False))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--start', type=Path, default=Path('runs/p6-3/cold/unified_v1'))
    p.add_argument('--smoke', action='store_true', help='Five minutes including 12 value-only generations')
    p.add_argument('--p53', type=Path, required=True)
    p.add_argument('--champ139533', type=Path, default=Path('runs/p5-2/p5-139533/policy_latest.pt'))
    p.add_argument('--champ157241', type=Path, default=Path('runs/p5-4/p5-157241/policy_latest.pt'))
    p.add_argument('--config', type=Path, default=Path('configs/local_5080.yaml'))
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--hours', type=float, default=1.)
    p.add_argument('--lr', type=float)
    p.add_argument('--final-lr', type=float)
    p.add_argument('--decay', type=int)
    p.add_argument('--resume', action='store_true')
    p.add_argument('--extend-from', type=Path, help='P6-4 one-hour run to extend into a separate --out directory')
    args = p.parse_args()
    if not math.isfinite(args.hours) or args.hours <= 0:
        p.error('Expected positive training hours')
    with ExitStack() as stack:
        run(args, stack)


if __name__ == '__main__':
    main()
