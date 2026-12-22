"""Waiting queue order for continuous batching."""

from typing import Protocol

from forkserve.engine.sequence import SeqState, Sequence
from forkserve.kvcache.manager import KVCacheManager


class Policy(Protocol):
    """Order waiting work without changing the sequences or their cache claims."""

    def order(
        self, waiting: list[Sequence], running: list[Sequence], kv: KVCacheManager
    ) -> list[Sequence]: ...


class FCFSPolicy:
    """Keep queue order, with preempted work first."""

    def order(
        self, waiting: list[Sequence], running: list[Sequence], kv: KVCacheManager
    ) -> list[Sequence]:
        """Preserve arrival order within each priority."""
        return sorted(waiting, key=lambda seq: seq.state != SeqState.PREEMPTED)


class ForkAffinityPolicy:
    """Keep related work together while limiting how often anyone can be passed over.

    Order: requests passed over too often, then preempted ones, then siblings of running
    sequences, then arrival order. Members of a fork group are kept next to each other because
    they share blocks. The cost is O(n log n) in the queue length.
    """

    def __init__(self, max_overtakes: int = 64) -> None:
        if max_overtakes < 0:
            raise ValueError("max_overtakes must be nonnegative")
        self.max_overtakes = max_overtakes
        self._overtakes: dict[str, int] = {}

    def order(
        self, waiting: list[Sequence], running: list[Sequence], kv: KVCacheManager
    ) -> list[Sequence]:
        """Rank the queue and remember who was passed over this round."""
        if all(s.fork_group_id is None and s.state != SeqState.PREEMPTED for s in waiting):
            self._overtakes = {}
            return waiting.copy()  # nothing to reorder, so arrival order stands
        active = {seq.fork_group_id for seq in running if seq.fork_group_id is not None}
        ranked = sorted(waiting, key=lambda seq: self._rank(seq, active))  # stable sort
        result = self._group_siblings(ranked, active)
        self._count_overtakes(waiting, result)
        return result

    def _rank(self, seq: Sequence, active: set[str]) -> tuple[bool, bool, bool]:
        return (
            self._overtakes.get(seq.seq_id, 0) <= self.max_overtakes,
            seq.state != SeqState.PREEMPTED,
            seq.fork_group_id not in active,
        )

    def _group_siblings(self, ranked: list[Sequence], active: set[str]) -> list[Sequence]:
        """Pull equally ranked siblings up to the first of them, most cached tokens first."""
        groups: dict[object, list[Sequence]] = {}
        for seq in ranked:
            alone = seq.fork_group_id is None
            key = seq.seq_id if alone else (seq.fork_group_id, self._rank(seq, active))
            groups.setdefault(key, []).append(seq)
        return [
            seq
            for group in groups.values()
            for seq in sorted(group, key=lambda member: -member.num_computed)
        ]

    def _count_overtakes(self, waiting: list[Sequence], result: list[Sequence]) -> None:
        """Add one to everybody who now stands behind somebody that arrived later."""
        arrival = {seq.seq_id: index for index, seq in enumerate(waiting)}
        counts: dict[str, int] = {}
        latest = -1
        for seq in result:
            position = arrival[seq.seq_id]
            counts[seq.seq_id] = self._overtakes.get(seq.seq_id, 0) + int(latest > position)
            latest = max(latest, position)
        self._overtakes = counts
