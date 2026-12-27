import numpy as np
import pytest
import torch

from ddz.cli.distill_unified import export, validate
from ddz.nn.model import Model, load_arch_config
from ddz.train import distill as kd


def test_splits_and_teacher_replay(tmp_path):
    torch.manual_seed(18)
    dev = torch.device('cpu')
    seeds = [kd.seed(split, i) for split in ('search', 'validation', 'train') for i in range(96)]
    assert len(set(seeds)) == 288 and all(2**62 <= s < 2**63 for s in seeds)
    teacher = Model(load_arch_config('large_v1')).export_policy()
    raw = kd.collect(teacher, None, 'validation', 0, 24, dev)
    batches = list(kd.minibatches(raw, 256, np.random.default_rng(61), dev))
    assert sum(len(b.picks) for b in batches) == int((np.diff(raw['offsets']) > 1).sum())
    for b in batches:
        # Replay changes row order, excludes forced moves, and sometimes used
        # a different bid controller. Labels must still be the teacher's.
        with torch.no_grad():
            logits = teacher.act_logits(b.obs, b.legal)
        soft = kd.segment_log_softmax(logits, b.legal.offsets, b.owner).exp()
        soft[b.picks] += 1.
        torch.testing.assert_close(soft / 2, b.probs)
        assert torch.all(b.probs[b.picks] >= .5)
        assert torch.all(b.legal.offsets.diff() > 1)
    student = kd.Student('unified_v1_small', dev, .0003)
    for b in batches:
        assert torch.isfinite(student.update(b, .0003)).all()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in student.model.parameters())
    assert 0 <= validate(student, batches)['play'] <= 1
    result = export({'small': student}, tmp_path, 1)
    critic = torch.load(tmp_path / 'small/critic.pt', weights_only=True)
    assert critic['policy'] == result['small']['sha256']
    student.model.critic_head.load_state_dict(critic['critic'])


def test_search_rejects_different_teacher(tmp_path):
    (tmp_path / 'search.json').write_text('{"teacher":"other"}')
    with pytest.raises(ValueError, match='Mismatched'):
        kd.search_examples(tmp_path, 'teacher', torch.device('cpu'))


def test_partner_labels_require_matching_seat_and_deal():
    # Landlord 0, current-policy seats 1 and 2. One external turn is omitted.
    seats = np.array([1, 2, 1, 2, 1, 2])
    pub = np.zeros((6, 109), dtype=np.uint8)
    pub[:, 3] = 1
    pub[np.arange(6), 15 + (3 - seats)] = 1
    hands = np.zeros((6, 3, 15), dtype=np.uint8)
    hands[0, 0, :5] = 1
    hands[0, 0, 11:] = [4, 2, 1, 1]
    hands[1, 1, 12] = 1
    rec = np.zeros((12, 19), dtype=np.uint8)
    rec[::2, 15] = [0, 1, 2, 3, 4, 5]
    labels = kd.partner_targets(dict(public=pub, private=hands, seats=seats, legal_rec=rec,
                                    episode_ids=np.array([1, 1, 1, 1, 2, 2]),
                                    redeal_idxs=np.array([0, 0, 0, 0, 0, 1]),
                                    offsets=np.arange(0, 13, 2), picks=np.zeros(6, dtype=int)))
    assert labels[:, 2].tolist() == [1, 2, 3, -1, -1, -1]
    assert labels[:2, 1].tolist() == [91, 4]
    assert labels[0, 3+11] == labels[0, 3+13] == labels[0, 3+15] == 1


def test_refine_preserves_start_and_removes_private_heads(tmp_path):
    torch.manual_seed(6301)
    device = torch.device('cpu')
    old = Model(load_arch_config('unified_v1'))
    teacher = old.export_policy()
    model = kd.extend_inputs(old)
    student = kd.Student('unified_v1', device, .0002, model=model)
    raw = kd.collect(teacher, None, 'refine', 0, 12, device)
    b = next(kd.minibatches(raw, 512, np.random.default_rng(2), device, partner=True))
    torch.testing.assert_close(teacher.act_logits(b.obs, b.legal),
                               model.export_policy().act_logits(b.obs, b.legal), atol=1e-5, rtol=1e-4)
    loss = model.partner_head.loss(model.encode(b.obs), b.partner)
    loss.backward()
    assert model.trunk.in_proj.weight.grad.abs().sum() > 0
    assert all(p.grad is None for p in model.critic_head.parameters())
    assert torch.isfinite(student.update(b, .0002)).all()
    export({'large': student}, tmp_path, 1)
    clone, policy, _ = kd.initialize(tmp_path / 'large')
    assert all(torch.equal(v, clone.state_dict()[k]) for k, v in model.state_dict().items())
    assert not any(k.startswith(('partner', 'critic')) for k in policy.state_dict())
    assert sum(p.numel() for p in policy.parameters()) == model.count_parameters()['deploy']
