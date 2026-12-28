"""Ranges are inputs to deal_seed, not already permuted deal seeds."""
from ddz.train.league import DEAL_SCHEME


def reserve_range(purpose, start, stop, source_sha256, ordered_seed_sha256=None):
    if not 0 <= start < stop <= 1 << 62:
        raise ValueError("Invalid deal ID range")
    return dict(purpose=purpose, scheme=DEAL_SCHEME, master_seed=4242, start=start, stop=stop,
                source_sha256=source_sha256, ordered_seed_sha256=ordered_seed_sha256)


def validate_disjoint(*ranges):
    previous = 0
    for entry in sorted(ranges, key=lambda x: x['start']):
        if entry['scheme'] != DEAL_SCHEME or entry['master_seed'] != 4242:
            raise ValueError("Incompatible deal permutation")
        if not previous <= entry['start'] < entry['stop'] <= 1 << 62:
            raise ValueError("Overlapping or invalid deal IDs")
        previous = entry['stop']
