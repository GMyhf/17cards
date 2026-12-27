"""Sampling, payout signs and matching for the two live search workers."""
import pytest

from ddz.cli.paired_search import ARMS, OPPONENTS, block_scores, fixed_seats, lineups, shared_landlord
from ddz.train.arena import DEV_BASE


def test_shared_role_rotation_and_native_seat_rotation():
    seed = DEV_BASE + 6452
    landlord = shared_landlord(seed)
    for reverse in (True, False):
        for i in range(3):
            rows = list(lineups(seed, ['direct', 'shared', 'free'], i, reverse))
            assert len(rows) == 26
            assert rows[0][3][i] != rows[1][3][i]
            assert all(a != b for a, b in zip(rows[0][3], rows[1][3]))
            for task, opp, j, seats in rows:
                assert j == ((landlord+i) % 3 if task == 'shared' else i)
                fixed = fixed_seats(task, seats)
                if task == 'direct':
                    assert set(seats) == set(ARMS) and not fixed
                elif task == 'shared':
                    assert fixed == (0, 1, 2)
                else:
                    assert fixed == tuple(k for k, actor in enumerate(seats) if actor == opp)
        focus = list(lineups(seed, ['focus'], 0, reverse))
        assert len(focus) == 4
        for _, opp, j, seats in focus:
            assert j == landlord
            assert (seats[j] == opp) == (opp == 'perfectdou')
            assert seats.count(opp) == (2 if opp == 'douzero-wp' else 1)
    with pytest.raises(ValueError):
        list(lineups(seed, ['focus', 'shared'], 0, False))


def test_paired_payoffs_do_not_double_count_or_mix_focus_tables():
    def score(tasks, reverse):
        tables = []
        for task, opp, j, seats in lineups(DEV_BASE, tasks, 0, reverse):
            first = seats[j]
            actor = first if first in ARMS else seats[(j+1) % 3]
            # Test arithmetic on fixed settlements. A pair's raw unit is half
            # the opposing landlord's loss, even for unequal individual doubles.
            v = {'candidate': 6, 'reference': 2}[actor]
            if first == opp and task != 'direct':
                v = -2*v
            r = [v, -v//3, -v+v//3]
            tables.append(dict(task=task, opponent=opp, focal=j, landlord=j, seats=seats,
                               reward=r[-j:]+r[:-j]))
        return block_scores(dict(case=dict(tasks=tasks), tables=tables))

    for reverse in (False, True):
        a = score(['direct', 'shared', 'free'], reverse)
        assert a['direct'] == 2
        for mode in ('shared', 'free'):
            for opp in (*OPPONENTS, 'equal'):
                assert a[f'{mode}/{opp}/change'] == 6
        b = score(['focus'], reverse)
        assert b['pair/perfectdou/change'] == 4
        assert b['landlord/douzero-wp/change'] == 4
        assert all(a[k] == v and 'equal' not in k for k, v in b.items())
