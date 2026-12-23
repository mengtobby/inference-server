"""Which block paths each sequence shares with others through forks.

A fork shares the paths of its prefix between the parent and its children. A block that any of
them seals later on one of those paths is one the others can use, so it is not private (see
docs/design-review.md, I2). A path is named by its chain (prefix_tree.chain_hash).

A parent and everything forked from it form a family with one count per path. A fork adds its
paths while at least two of its members (the parent and its children) are still remembered, and
takes them back when only one is left: nobody remains to share them with. The last member then
drops the fork too, so a session forked again and again holds only forks that are still alive.
"""

from collections import Counter
from dataclasses import dataclass


@dataclass(eq=False)
class _Fork:
    chains: list[int]
    family: Counter[int]
    members: set[str]


class ForkFamilies:
    """Fork records for every sequence that has forked or been forked."""

    def __init__(self) -> None:
        self._family: dict[str, Counter[int]] = {}
        self._forks: dict[str, list[_Fork]] = {}

    def __bool__(self) -> bool:
        return bool(self._forks)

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

    def record(self, parent: str, children: list[str], chains: list[int]) -> None:
        """A parent forked into these children, sharing the paths named by `chains`."""
        family = self._family.setdefault(parent, Counter())
        fork = _Fork(chains, family, {parent, *children})
        family.update(chains)
        self._forks.setdefault(parent, []).append(fork)
        for child in children:
            self._family[child] = family
            self._forks[child] = [fork]

    def forget(self, seq_id: str) -> None:
        """Drop a sequence that has ended; a fork left with one member gives its paths back."""
        self._family.pop(seq_id, None)
        for fork in self._forks.pop(seq_id, ()):
            fork.members.discard(seq_id)
            if len(fork.members) == 1:
                self._end(fork, next(iter(fork.members)))

    def _end(self, fork: _Fork, last: str) -> None:
        """Nobody is left to share this fork's paths with its last member."""
        for chain in fork.chains:
            fork.family[chain] -= 1
            if fork.family[chain] <= 0:
                del fork.family[chain]
        records = self._forks[last]
        records.remove(fork)
        if not records:
            del self._forks[last]
            del self._family[last]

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
        expected: dict[int, Counter[int]] = {}
        for key, fork in forks.items():
            assert fork.members == holders[key] and len(fork.members) > 1, "fork members"
            expected.setdefault(id(fork.family), Counter()).update(fork.chains)
        for family in {id(f): f for f in self._family.values()}.values():
            assert family == expected.get(id(family), Counter()), "family path counts"
