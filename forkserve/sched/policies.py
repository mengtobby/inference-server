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
    """Keep related work together while limiting repeated overtakes."""

    def __init__(self, max_overtakes: int = 64) -> None:
        if max_overtakes < 0:
            raise ValueError("max_overtakes must be nonnegative")
        self.max_overtakes = max_overtakes
        self._overtakes: dict[str, int] = {}

    def order(
        self, waiting: list[Sequence], running: list[Sequence], kv: KVCacheManager
    ) -> list[Sequence]:
        """Prefer preempted and active siblings; age prevents indefinite overtaking."""
        if all(s.fork_group_id is None and s.state != SeqState.PREEMPTED for s in waiting):
            self._overtakes = {}
            return waiting.copy()  # nothing to reorder, so arrival order stands
        ids = {seq.seq_id for seq in waiting}
        self._overtakes = {key: value for key, value in self._overtakes.items() if key in ids}
        active = {seq.fork_group_id for seq in running if seq.fork_group_id is not None}
        positions = {seq.seq_id: index for index, seq in enumerate(waiting)}
        result = sorted(
            waiting,
            key=lambda s: (
                self._overtakes.get(s.seq_id, 0) <= self.max_overtakes,
                s.state != SeqState.PREEMPTED,
                s.fork_group_id not in active,
                positions[s.seq_id],
            ),
        )
        result = self._group_siblings(result, active, kv)
        for index, seq in enumerate(result):
            overtaken = sum(
                positions[other.seq_id] > positions[seq.seq_id] for other in result[:index]
            )
            self._overtakes[seq.seq_id] = self._overtakes.get(seq.seq_id, 0) + overtaken
        return result

    def _group_siblings(
        self, ordered: list[Sequence], active: set[str], kv: KVCacheManager
    ) -> list[Sequence]:
        result: list[Sequence] = []
        pending = ordered.copy()
        while pending:
            seq = pending.pop(0)
            result.append(seq)
            if seq.fork_group_id is None:
                continue
            siblings = [
                s
                for s in pending
                if s.fork_group_id == seq.fork_group_id
                and s.state == seq.state
                and (self._overtakes.get(s.seq_id, 0) > self.max_overtakes)
                == (self._overtakes.get(seq.seq_id, 0) > self.max_overtakes)
                and (s.fork_group_id in active) == (seq.fork_group_id in active)
            ]
            siblings.sort(key=lambda s: -kv.peek_prefix(s.tokens))
            for sibling in siblings:
                pending.remove(sibling)
                result.append(sibling)
        return result
