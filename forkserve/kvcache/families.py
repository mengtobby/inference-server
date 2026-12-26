"""Which block paths each sequence shares with others through forks.

A fork shares the paths of its prefix between the parent and its children. A block that any of
them seals later on one of those paths is one the others can use, so it is not private (see
docs/design-review.md, I2). A path is named by its chain (prefix_tree.chain_hash).

A parent and everything forked from it form a family with one count per path for each live fork
that holds it. A fork counts while at least two of its members (the parent and its children) are
remembered. When a sequence is forgotten, the forks it leaves with one member each end, and the
others go on without it. One new fork then links what it joined: it holds the paths that at
least two of its groups hold (one member of each fork still alive, and the last member of each
ended fork), and takes in each group that holds any of them. So
siblings whose parent ended, and a grandparent and grandchild whose middle ended, still share their
common prefix, however many children each fork had. The link holds only paths its groups share,
and forks link sequences without cycles, so there are always fewer forks than sequences: a session
forked and rewound again and again holds only the paths of forks still alive. A fork's paths stay
counted while two of its members are remembered, even if they have since rewound below them; that
only delays evicting those blocks.
"""

from array import array
from collections import Counter
from collections.abc import Iterable
from dataclasses import dataclass


@dataclass(eq=False)
class _Fork:
    chains: array[int]  # 8 bytes a path
    family: Counter[int]
    members: set[str]


class ForkFamilies:
    """Fork records for every sequence that has forked or been forked."""

    def __init__(self) -> None:
        self._family: dict[str, Counter[int]] = {}
        self._forks: dict[str, dict[_Fork, None]] = {}  # an ordered set, for fast removal

    def __bool__(self) -> bool:
        return bool(self._forks)

    def __contains__(self, seq_id: object) -> bool:
        return seq_id in self._forks

    def members(self) -> set[str]:
        """Every sequence with a fork record."""
        return set(self._forks)

    def size(self, seq_id: str) -> int:
        """How many paths the sequence's family shares."""
        return len(self._family.get(seq_id, ()))

    def shares(self, seq_id: str, chain: int) -> bool:
        """Whether another member of the sequence's family can use the block at this path."""
        family = self._family.get(seq_id)
        return family is not None and chain in family

    def record(self, parent: str, children: list[str], chains: Iterable[int]) -> None:
        """A parent forked into these children, sharing the paths named by `chains`."""
        family = self._family.setdefault(parent, Counter())
        self._add(family, {parent, *children}, chains)

    def _add(self, family: Counter[int], members: set[str], chains: Iterable[int]) -> None:
        fork = _Fork(array("q", chains), family, members)
        family.update(fork.chains)
        for member in members:
            self._family[member] = family
            self._forks.setdefault(member, {})[fork] = None

    def forget(self, seq_id: str) -> None:
        """Drop a sequence that has ended, keeping what its relatives still share."""
        self._family.pop(seq_id, None)
        forks = list(self._forks.pop(seq_id, {}))
        for fork in forks:
            fork.members.discard(seq_id)
        ended = [fork for fork in forks if len(fork.members) == 1]
        alive = [fork for fork in forks if len(fork.members) > 1]
        if not ended and len(alive) < 2:
            return  # nothing it linked is lost
        family = forks[0].family
        members, chains = _link(alive, ended)
        for fork in ended:
            self._retire(fork)
        if len(members) > 1:
            self._add(family, members, sorted(chains))

    def _retire(self, fork: _Fork) -> None:
        """Remove a fork from its family's counts and its members' records."""
        for chain in fork.chains:
            fork.family[chain] -= 1
            if fork.family[chain] <= 0:
                del fork.family[chain]
        for member in fork.members:
            records = self._forks[member]
            del records[fork]
            if not records:
                del self._forks[member]
                del self._family[member]

    def records(self, seq_id: str) -> int:
        """How many live forks the sequence belongs to."""
        return len(self._forks.get(seq_id, ()))

    def stored_paths(self) -> int:
        """How many path names all live forks hold, at 8 bytes each."""
        forks = {fork for records in self._forks.values() for fork in records}
        return sum(len(fork.chains) for fork in forks)

    def keep_only(self, keep: set[str]) -> "ForkFamilies":
        """Forget every sequence not in `keep`, for a cache rebuilt without them."""
        for seq_id in self.members() - keep:
            self.forget(seq_id)
        return self

    def check(self) -> None:
        """Each live fork lists its members, and each family counts its live forks' paths."""
        assert set(self._family) == set(self._forks), "fork records and families differ"
        holders: dict[int, set[str]] = {}
        forks: dict[int, _Fork] = {}
        for seq_id, records in self._forks.items():
            assert records, f"empty fork record: {seq_id}"
            for fork in records:
                assert fork.family is self._family[seq_id], f"fork in another family: {seq_id}"
                holders.setdefault(id(fork), set()).add(seq_id)
                forks[id(fork)] = fork
        # Forks link sequences without cycles (each fork adds new children, and a link joins one
        # member of each part an ending split), so there are fewer forks than sequences.
        assert not forks or len(forks) < len(self._forks), "more forks than sequences"
        expected: dict[int, Counter[int]] = {}
        for key, fork in forks.items():
            assert fork.members == holders[key] and len(fork.members) > 1, "fork members"
            expected.setdefault(id(fork.family), Counter()).update(fork.chains)
        for family in {id(f): f for f in self._family.values()}.values():
            assert family == expected.get(id(family), Counter()), "family path counts"


def _link(alive: list[_Fork], ended: list[_Fork]) -> tuple[set[str], set[int]]:
    """Members and paths of the fork that links what a forgotten sequence joined.

    Each fork still alive is one group, named by one of its members; the last member of each
    ended fork is another. The link holds the paths at least two groups hold, and its members are
    the groups holding any of them. Forks link sequences without cycles, so the groups are apart
    and one member each is enough.
    """
    held: dict[str, set[int]] = {}
    for fork in ended:
        held.setdefault(next(iter(fork.members)), set()).update(fork.chains)
    groups = [(min(fork.members), set(fork.chains)) for fork in alive] + list(held.items())
    counts = Counter(chain for _, chains in groups for chain in chains)
    common = {chain for chain, count in counts.items() if count > 1}
    return {name for name, chains in groups if chains & common}, common
