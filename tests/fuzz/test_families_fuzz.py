"""Random forks and endings checked against the true paths each sequence holds."""

import itertools
import random
from collections.abc import Iterator

import pytest

from forkserve.kvcache.families import ForkFamilies


def missed_shares(families: ForkFamilies, paths: dict[str, list[int]]) -> list[str]:
    """Paths two live sequences both hold that the records do not count as shared."""
    holders: dict[int, set[str]] = {}
    for seq_id, path in paths.items():
        for chain in path:
            holders.setdefault(chain, set()).add(seq_id)
    return [
        f"{seq_id} on {chain}"
        for chain, seqs in holders.items()
        if len(seqs) > 1
        for seq_id in seqs
        if not families.shares(seq_id, chain)
    ]


def fork_some(
    rng: random.Random,
    families: ForkFamilies,
    paths: dict[str, list[int]],
    names: Iterator[int],
) -> None:
    """Fork a random live sequence at a random point; children add tokens of their own."""
    parent = rng.choice(list(paths))
    prefix = paths[parent][: rng.randint(0, len(paths[parent]))]
    children = [f"s{next(names)}" for _ in range(rng.choice([1, 1, 2, 3]))]
    families.record(parent, children, prefix)
    for child in children:
        paths[child] = prefix + [next(names) for _ in range(rng.randint(0, 3))]
    if rng.random() < 0.3:  # the parent goes on past the fork point
        paths[parent] = paths[parent] + [next(names)]


@pytest.mark.parametrize("seed", range(40))
def test_families_never_miss_a_shared_path(seed: int) -> None:
    rng = random.Random(seed)
    families = ForkFamilies()
    names = itertools.count(1)
    paths: dict[str, list[int]] = {}
    for step in range(200):
        if not paths:
            paths[f"s{next(names)}"] = [next(names) for _ in range(rng.randint(1, 6))]
        elif len(paths) >= 6 or rng.random() < 0.45:
            ended = rng.choice(list(paths))
            del paths[ended]
            families.forget(ended)
        elif rng.random() < 0.2:  # a session rewinds and writes new tokens
            rewound = rng.choice(list(paths))
            kept = paths[rewound][: rng.randint(0, len(paths[rewound]))]
            paths[rewound] = kept + [next(names) for _ in range(rng.randint(0, 3))]
        else:
            fork_some(rng, families, paths, names)
        families.check()  # includes: fewer forks than sequences
        assert families.members() <= set(paths), f"step {step}: records of ended sequences"
        assert not missed_shares(families, paths), f"step {step}"
